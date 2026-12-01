"""Stage 2 conditioning with the Stage 1 retrieval encoders (relational_encoder_v2 family).

Two frozen ``StyleEncoder`` types for the unchanged FiLM/LoRA decoder pipeline (embed_styles, train_stage, run_benchmark):

  relational_v2  Blog post encoder (graph hier+rep+seq, or the fair hierarchical Transformer) from a phase-B run directory.
                 Support set of K posts -> mean of unit post vectors (exactly the Stage 1 retrieval profile).
  pan_story      PAN chunk encoder from a phase-PAN run directory. Each story -> sentence-aligned chunks (<= 400 tokens)
                 -> mean of unit chunk vectors (the Stage 1 story vector); support set of K stories -> mean of unit story vectors.

Raw texts are parsed once with the Stage 1 parser (spaCy + rich_post, same vocabulary) and cached on disk by
SHA-256 of the text (``ParseCache``), so re-embedding for another encoder or seed costs no parsing.
PAN stories that are already in the Stage 1 shards are taken from there (identical records, no re-parse).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sqlite3
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from .common import cached_file_hash, progress, sha256_text
from .encoders import ENCODER_WRAPPER_VERSION, StyleEncoder, _freeze

ROOT = Path(__file__).resolve().parents[1]
PHASE_Q = ROOT / "scripts/evaluation"
PHASE_PAN = ROOT / "scripts/preprocessing"
PARSE_CACHE = ROOT / "artifacts/style_transfer_v1/cache/stage1_parses.sqlite3"
CONDITIONING_VERSION = 1


# --------------------------------------------------------------------------- #
# Parse cache (text SHA-256 -> pickled record); records are parser outputs, encoder independent
# --------------------------------------------------------------------------- #
class ParseCache:
    def __init__(self, path: str | Path = PARSE_CACHE):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path, timeout=600) as db:
            db.execute("CREATE TABLE IF NOT EXISTS parses (kind TEXT, sha TEXT, blob BLOB, PRIMARY KEY (kind, sha))")

    def get_many(self, kind: str, shas: Sequence[str]) -> dict:
        out = {}
        with sqlite3.connect(self.path, timeout=600) as db:
            for i in range(0, len(shas), 900):
                part = list(shas[i:i + 900])
                q = f"SELECT sha, blob FROM parses WHERE kind = ? AND sha IN ({','.join('?' * len(part))})"
                out.update({s: pickle.loads(b) for s, b in db.execute(q, [kind, *part])})
        return out

    def put_many(self, kind: str, items: dict) -> None:
        with sqlite3.connect(self.path, timeout=600) as db:
            db.executemany("INSERT OR REPLACE INTO parses VALUES (?, ?, ?)",
                           [(kind, s, pickle.dumps(r, protocol=pickle.HIGHEST_PROTOCOL)) for s, r in items.items()])


_W = {}


def _init_post(vocabulary):
    from style_graphs import load_nlp
    from style_graphs.vocabulary import ViewVocabulary
    torch.set_num_threads(1)
    _W.update(nlp=load_nlp(), vocab=ViewVocabulary.from_dict(vocabulary))


def _parse_post(item):
    """Identical to prepare_reddit_protocol._parse (the parser behind every Blog/Reddit Stage 1 record)."""
    sha, text = item
    from style_transfer_v1.graph_text_data import encode_rich_post, rich_post
    doc = _W["nlp"](text)
    g = encode_rich_post(rich_post(doc), _W["vocab"])
    return sha, {"x": g.x.numpy().astype(np.float16), "node_id": g.node_id.numpy().astype(np.int16),
                 "edge_index": g.edge_index.numpy().astype(np.int32), "edge_type": g.edge_type.numpy().astype(np.int16),
                 "edge_family": g.edge_family.numpy().astype(np.int8), "tokens": [t.text for t in doc if not t.is_space]}


def _init_story(vocabulary, cap):
    sys.path.insert(0, str(PHASE_PAN))
    import prepare_pan20 as pp
    pp._init(vocabulary)
    pp.MAX_TOKENS = cap


def _parse_story(item):
    sys.path.insert(0, str(PHASE_PAN))
    import prepare_pan20 as pp
    return pp._parse(item)                       # (sha, [chunk records]); applies the same quote repair as Stage 1


def _vocabulary():
    return torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt", map_location="cpu",
                      weights_only=False)["vocabulary"]


def parse_texts(texts: Sequence[str], kind: str, cache: ParseCache, workers: int = 8, cap: int = 400) -> dict:
    """sha -> record ('post') or list of chunk records ('story<cap>'). Parses only cache misses (multiprocessing)."""
    shas = {sha256_text(t): t for t in texts}
    found = cache.get_many(kind, list(shas))
    todo = [(s, t) for s, t in shas.items() if s not in found]
    if todo:
        vocabulary = _vocabulary()
        init, fn, args = (_init_post, _parse_post, (vocabulary,)) if kind == "post" else (_init_story, _parse_story, (vocabulary, cap))
        new = {}
        with mp.get_context("spawn").Pool(max(1, min(workers, len(todo))), initializer=init, initargs=args) as pool:
            for sha, rec in progress(pool.imap(fn, todo, chunksize=4), total=len(todo), desc=f"parse {kind}", unit="text"):
                new[sha] = rec
                if len(new) >= 2000:
                    cache.put_many(kind, new); found.update(new); new = {}
        cache.put_many(kind, new); found.update(new)
    return found


# --------------------------------------------------------------------------- #
# Encoders
# --------------------------------------------------------------------------- #
def fingerprint_for(spec: dict) -> str:
    """Embedding-cache fingerprint from the spec alone (checkpoint hash + aggregation); no model is built."""
    run = ROOT / spec["run"]
    body = {"type": spec["type"], "wrapper": ENCODER_WRAPPER_VERSION, "conditioning": CONDITIONING_VERSION,
            "checkpoint": cached_file_hash(run / "best.pt")}
    if spec["type"] == "relational_v2":
        body["aggregate"] = "mean_unit_post"
    else:
        body.update(chunk_tokens=json.loads((run / "results.json").read_text())["args"].get("chunk_tokens", 400),
                    aggregate="mean_unit_story(mean_unit_chunk)")
    return sha256_text(json.dumps(body, sort_keys=True))[:24]

FT_TABLE = ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/fasttext_table.pt"
FT_EXTENSION = ROOT / "artifacts/style_transfer_v1/stage2_v2/fasttext_table_extension.pt"
FT_BINARY = ROOT / "data/raw/fasttext/crawl-300d-2M-subword.bin"


class FastTextTable:
    """Stage 1 frozen fastText table + an append-only extension for tokens Stage 1 never saw.

    Existing rows/indices are untouched, so seen tokens get identical vectors; a new token gets
    model.get_word_vector(token) from the same crawl-300d-2M-subword model (exactly what Stage 1's table
    builder would have stored), cast to float16 like the base table. The extension is persisted and shared."""

    def __init__(self):
        base = torch.load(FT_TABLE, map_location="cpu", weights_only=False)
        self.index, self.vectors = dict(base["index"]), base["vectors"]
        if FT_EXTENSION.exists():
            ext = torch.load(FT_EXTENSION, map_location="cpu", weights_only=False)
            self._append(ext["tokens"], ext["vectors"])
        self._model = None

    def _append(self, tokens, vectors):
        start = self.vectors.shape[0]
        self.index.update({t: start + i for i, t in enumerate(tokens)})
        self.vectors = torch.cat([self.vectors, vectors.to(self.vectors.dtype)])

    def cover(self, tokens) -> int:
        """Add vectors for unseen tokens; returns the number added (persisted to the extension file)."""
        new = sorted({t for t in tokens if t not in self.index})
        if not new:
            return 0
        if self._model is None:
            import fasttext
            self._model = fasttext.load_model(str(FT_BINARY))
        vec = torch.from_numpy(np.stack([self._model.get_word_vector(t) for t in new]).astype(np.float16))
        self._append(new, vec)
        ext = torch.load(FT_EXTENSION, map_location="cpu", weights_only=False) if FT_EXTENSION.exists() else {"tokens": [], "vectors": vec[:0]}
        known = set(ext["tokens"])
        keep = [i for i, t in enumerate(new) if t not in known]                 # another process may have added some meanwhile
        FT_EXTENSION.parent.mkdir(parents=True, exist_ok=True)
        tmp = FT_EXTENSION.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"schema": "s2_fasttext_extension_v1", "model": "crawl-300d-2M-subword", "base": str(FT_TABLE.relative_to(ROOT)),
                    "tokens": ext["tokens"] + [new[i] for i in keep], "vectors": torch.cat([ext["vectors"], vec[keep]])}, tmp)
        tmp.replace(FT_EXTENSION)
        return len(new)


class RelationalV2StyleEncoder(StyleEncoder):
    """Blog Stage 1 encoder (phase-B run dir). K posts -> mean of unit post vectors.

    Model rebuild mirrors evaluate_reddit_retrieval.graph_embedder (graph_v2 branch, checked to reproduce the saved
    Blog R@1 K5), except that the fastText index can grow for tokens outside the Stage 1 table."""

    def __init__(self, run: str | Path, *, device: str = "cpu", workers: int = 8):
        super().__init__()
        import style_transfer_v1.relational_encoder_v2 as v2
        from style_transfer_v1.phase_a import load_validation_graphs
        from style_transfer_v1.relational_encoder_v2 import CharHasher, RelationalStyleEncoderV2, collate, prepare_record
        self.run, self.device, self.workers = Path(run), device, workers
        ck = torch.load(self.run / "best.pt", map_location=device, weights_only=False)
        native = json.loads((self.run / "results.json").read_text()).get("native")   # None for encoders without the Blog protocol (Reddit)
        self.saved_k5 = native["5"]["r1"]["mean"] if native else None
        a, words, chars = ck["args"], ck["words"], CharHasher()
        labels = load_validation_graphs()["vocabulary"]
        n_nodes, edge_labels = len(labels["node_labels"]), labels["edge_labels"]
        edges = sorted(a["edges"])
        rel_rows = next(t.shape[0] for k, t in ck["model"].items() if k.endswith(("rel.weight", "edge_rel.weight")))
        v2.EXTRA_RELATIONS = rel_rows - len(edge_labels)
        self.ft = FastTextTable() if "ft" in a["lexical"].split("+") else None
        self.model = RelationalStyleEncoderV2(n_nodes, len(edge_labels), [l.startswith("dep:") for l in edge_labels], word_vocab=len(words) + 2,
                                              ft_vectors=self.ft.vectors if self.ft else None, lexical=a["lexical"], edges=edges,
                                              message=a["message"], readout=a["readout"], layers=a["layers"], hidden=a["hidden"],
                                              syntax=a.get("syntax") or (), mixer=a.get("mixer", "graph"), pos_init=a.get("pos_init", "normal")).to(device)
        self.model.load_state_dict(ck["model"])
        _freeze(self.model)
        self._prep = lambda r: prepare_record(r, edges=edges, words=words, chars=chars, edge_labels=edge_labels, scramble=a["scramble"],
                                              ft_index=self.ft.index if self.ft else None, syntax=a.get("syntax") or (),
                                              token_sentence=(a.get("mixer") or "").startswith("hier_transformer"))
        self._collate = lambda gs: collate(gs, device)
        self.cache = ParseCache()
        self.name = self.run.name
        self.dim = int(self._embed([self._probe()]).shape[1])

    @torch.no_grad()
    def _embed(self, records):
        if self.ft is not None and self.ft.cover(t for r in records for t in r["tokens"]):
            self.model.ft_vectors = self.ft.vectors.float().to(self.device)    # non-persistent buffer: grow in place of reload
        out = [self.model(self._collate([self._prep(r) for r in records[i:i + 32]])).float().cpu() for i in range(0, len(records), 32)]
        return torch.cat(out).numpy()

    def _probe(self):
        return next(iter(parse_texts(["A short probe sentence."], "post", self.cache, workers=1).values()))

    @property
    def fingerprint(self) -> str:
        return fingerprint_for({"type": "relational_v2", "run": str(self.run)})

    @torch.no_grad()
    def embed_support_sets(self, support_sets, batch_size: int = 64) -> torch.Tensor:
        flat = [t for texts in support_sets for t in texts]
        recs = parse_texts(flat, "post", self.cache, self.workers)
        uniq = list(dict.fromkeys(sha256_text(t) for t in flat))
        vec = dict(zip(uniq, F.normalize(torch.from_numpy(self._embed([recs[s] for s in uniq])).float(), dim=1)))
        return torch.stack([torch.stack([vec[sha256_text(t)] for t in texts]).mean(0) for texts in support_sets])


class PanStoryStyleEncoder(StyleEncoder):
    """PAN Stage 1 chunk encoder (phase-PAN run dir). Story -> mean of unit chunk vectors; K stories -> mean of unit story vectors."""

    def __init__(self, run: str | Path, *, device: str = "cpu", workers: int = 16):
        super().__init__()
        sys.path.insert(0, str(PHASE_PAN))
        from pan_common import load_encoder
        import longtext
        self.run, self.device, self.workers = Path(run), device, workers
        self.model, self.prep, saved = load_encoder(self.run, device)
        _freeze(self.model)
        self.saved_k5 = saved["native"]["5"]["r1"]["mean"]
        self.options = longtext.options(saved["args"])
        self.cap = self.options["chunk_tokens"]
        self.cache = ParseCache()
        self.name = self.run.name
        self.dim = int(self._chunks([self._probe()]).shape[1])

    def _probe(self):
        return parse_texts(["A short probe sentence. It has two sentences."], f"story{self.cap}", self.cache, workers=1, cap=self.cap).popitem()[1][0]

    @property
    def fingerprint(self) -> str:
        return fingerprint_for({"type": "pan_story", "run": str(self.run)})

    @torch.no_grad()
    def _chunks(self, chunks):
        from style_transfer_v1.relational_encoder_v2 import collate
        out = [self.model(collate([self.prep(c) for c in chunks[i:i + 32]], self.device)).float().cpu() for i in range(0, len(chunks), 32)]
        return F.normalize(torch.cat(out), dim=1)

    def story_chunks(self, texts):
        """sha -> chunk records: Stage 1 shards first (fit/dev/val; identical records), then the parse cache / parser."""
        import longtext
        from pan_common import load_split
        need = {sha256_text(t): t for t in texts}
        if not hasattr(self, "_shard"):
            self._shard = {}
            for split in ("fit", "dev", "val"):
                stories = load_split(split, self.cap)
                if longtext.active(self.options):
                    longtext.annotate(stories)
                self._shard.update({s["sha"]: s["chunks"] for s in stories})
        out = {s: self._shard[s] for s in need if s in self._shard}
        rest = [t for s, t in need.items() if s not in out]
        if rest:
            parsed = parse_texts(rest, f"story{self.cap}", self.cache, self.workers, cap=self.cap)
            if longtext.active(self.options):
                tmp = [{"sha": s, "chunks": parsed[s]} for s in parsed]
                longtext.annotate(tmp)
                parsed = {x["sha"]: x["chunks"] for x in tmp}
            out.update({s: parsed[s] for s in (sha256_text(t) for t in rest)})
        return out

    @torch.no_grad()
    def story_vectors(self, texts) -> dict:
        chunks = self.story_chunks(texts)
        vec = {}
        for sha, cs in progress(list(chunks.items()), desc="story vectors", unit="story", leave=False, disable=len(chunks) < 50):
            vec[sha] = F.normalize(self._chunks(cs).mean(0), dim=0)
        return vec

    @torch.no_grad()
    def embed_support_sets(self, support_sets, batch_size: int = 64) -> torch.Tensor:
        vec = self.story_vectors([t for texts in support_sets for t in texts])
        return torch.stack([torch.stack([vec[sha256_text(t)] for t in texts]).mean(0) for texts in support_sets])


def build(spec: dict, device: str = "cpu") -> StyleEncoder:
    if spec["type"] == "relational_v2":
        return RelationalV2StyleEncoder(ROOT / spec["run"], device=device, workers=spec.get("workers", 8))
    if spec["type"] == "pan_story":
        return PanStoryStyleEncoder(ROOT / spec["run"], device=device, workers=spec.get("workers", 16))
    raise ValueError(spec["type"])
