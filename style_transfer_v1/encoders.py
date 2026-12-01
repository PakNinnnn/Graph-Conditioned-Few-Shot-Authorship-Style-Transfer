"""Frozen style encoders and the style-embedding cache."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from . import console
from .common import cached_file_hash, progress, sha256_text

ENCODER_WRAPPER_VERSION = 1


class StyleEncoder(nn.Module):
    """Interface: map K reference texts per example to a fixed-size vector."""

    name: str = "abstract"
    dim: int = 0

    @property
    def fingerprint(self) -> str:
        raise NotImplementedError

    def embed_support_sets(self, support_sets: Sequence[Sequence[str]], batch_size: int = 64) -> torch.Tensor:
        raise NotImplementedError


def _freeze(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class WegmannStyleEncoder(StyleEncoder):
    """Mean-pooled AnnaWegmann/Style-Embedding over references (TinyStyler's conditioning)."""

    def __init__(self, model_name: str = "AnnaWegmann/Style-Embedding", *, revision: str | None = None, device: str = "cpu", max_length: int = 512):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        console.info(f"loading style model {model_name} …")
        self.model_name, self.revision, self.device, self.max_length = model_name, revision, device, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = _freeze(AutoModel.from_pretrained(model_name, revision=revision)).to(device)
        self.dim = self.model.config.hidden_size
        self.name = "wegmann_style_embedding"

    @property
    def fingerprint(self) -> str:
        return sha256_text(json.dumps({"type": "wegmann", "model": self.model_name, "revision": self.revision, "max_length": self.max_length}))[:24]

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str], batch_size: int = 64) -> torch.Tensor:
        outputs = []
        for offset in progress(range(0, len(texts), batch_size), desc="wegmann", unit="batch", leave=False, disable=len(texts) <= 4 * batch_size):
            inputs = self.tokenizer(list(texts[offset:offset + batch_size]), return_tensors="pt", padding=True, truncation=True, max_length=self.max_length).to(self.device)
            hidden = self.model(**inputs)[0]
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            outputs.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)).float().cpu())
        return torch.cat(outputs) if outputs else torch.empty((0, self.dim))

    def embed_support_sets(self, support_sets, batch_size: int = 64) -> torch.Tensor:
        return torch.stack([self.embed_texts(texts, batch_size).mean(0) for texts in support_sets])


def build_encoder(spec: dict, *, device: str = "cpu") -> StyleEncoder:
    """Stage 1 encoders as frozen conditioning: 'relational_v2' (posts / comments) or 'pan_story' (chunked stories)."""
    if spec["type"] in ("relational_v2", "pan_story"):
        from .relational_conditioning import build
        return build(spec, device=device)
    raise ValueError(f"unknown encoder type {spec['type']}")


def spec_fingerprint(spec: dict) -> str:
    """Encoder fingerprint without loading the encoder."""
    from .relational_conditioning import fingerprint_for
    return fingerprint_for(spec)


def attach_style_keys(rows: Sequence[dict], fingerprint: str, cache: EmbeddingCache) -> dict[str, np.ndarray]:
    """Set ``row['style_key']`` from support hashes; fail if any embedding is missing."""
    for row in rows:
        row["style_key"] = embedding_key_from_hashes(fingerprint, row["support_text_sha256"])
    keys = sorted({row["style_key"] for row in rows})
    found = cache.get_many(keys)
    if len(found) != len(keys):
        raise RuntimeError(f"{len(keys) - len(found)} style embeddings missing from {cache.path}; run scripts/preprocessing/embed_styles.py first")
    return found


def embedding_key_from_hashes(encoder_fingerprint: str, support_hashes: Sequence[str]) -> str:
    """Key = encoder/checkpoint/version fingerprint + ordered support-text SHA-256s."""
    return sha256_text(json.dumps({"encoder": encoder_fingerprint, "supports": list(support_hashes)}))


def embedding_key(encoder_fingerprint: str, support_texts: Sequence[str]) -> str:
    return embedding_key_from_hashes(encoder_fingerprint, [sha256_text(text) for text in support_texts])


class EmbeddingCache:
    """SQLite store of float32 style vectors; safe for one writer, many readers."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._connection() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, encoder TEXT, dim INTEGER, vector BLOB, meta TEXT)")

    def _connection(self):
        if not hasattr(self._local, "connection"):
            self._local.connection = sqlite3.connect(self.path, timeout=60)
        return self._local.connection

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        output = {}
        connection = self._connection()
        for offset in range(0, len(keys), 900):
            chunk = list(keys[offset:offset + 900])
            placeholders = ",".join("?" * len(chunk))
            for key, dim, blob in connection.execute(f"SELECT key, dim, vector FROM embeddings WHERE key IN ({placeholders})", chunk):
                output[key] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        return output

    def put_many(self, rows: Sequence[tuple[str, str, np.ndarray, dict]]) -> None:
        with self._connection() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?)",
                [(key, encoder, int(vector.shape[0]), np.asarray(vector, dtype=np.float32).tobytes(), json.dumps(meta)) for key, encoder, vector, meta in rows],
            )

    def __len__(self) -> int:
        return self._connection().execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]


def embed_with_cache(encoder: StyleEncoder, cache: EmbeddingCache, support_sets: Sequence[Sequence[str]], metas: Sequence[dict] | None = None, batch_size: int = 64) -> tuple[list[str], dict[str, np.ndarray]]:
    """Return keys and vectors, computing only cache misses."""
    keys = [embedding_key(encoder.fingerprint, texts) for texts in support_sets]
    found = cache.get_many(list(dict.fromkeys(keys)))
    missing = [(index, key) for index, key in enumerate(keys) if key not in found]
    unique_missing = list({key: index for index, key in missing}.items())
    for offset in progress(range(0, len(unique_missing), batch_size), desc="style embeddings", unit="batch", leave=False, disable=len(unique_missing) <= batch_size):
        chunk = unique_missing[offset:offset + batch_size]
        vectors = encoder.embed_support_sets([support_sets[index] for _, index in chunk], batch_size=batch_size).numpy()
        cache.put_many([(key, encoder.fingerprint, vector, (metas[index] if metas else {})) for (key, index), vector in zip(chunk, vectors)])
        found.update({key: vector for (key, _), vector in zip(chunk, vectors)})
    return keys, found
