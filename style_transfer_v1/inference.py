"""Reusable inference API: unseen-author references -> style vector -> rewrite.

Example::

    system = TransferSystem.from_checkpoint("…/best.pt", encoder_spec={"type": "relational_v2", "run": "…"}, device="cuda:0")
    outputs = system.transfer(["source text"], [["ref post 1", "ref post 2"]])
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch

from .common import progress, stable_seed
from .encoders import EmbeddingCache, StyleEncoder, build_encoder, embed_with_cache
from .model import StylePrefixT5, load_checkpoint

CONTROLS = ("correct", "zero", "random", "swapped")


def apply_style_control(styles, target_authors, control, seed, groups=None, *, share_group_assignment=False):
    """Replace style vectors according to a diagnostic control."""
    if styles is None or control == "correct":
        return styles
    if control == "zero":
        return np.zeros_like(styles)
    return styles[np.asarray(control_assignment(target_authors, control, seed, groups, share_group_assignment=share_group_assignment))]


@dataclass
class GenerationConfig:
    do_sample: bool = True
    top_p: float = 0.8          # TinyStyler eval: top_p 0.8, temperature 1.0, max 80
    temperature: float = 1.0
    num_beams: int = 1
    max_new_tokens: int = 80
    max_input_tokens: int = 80
    num_return_sequences: int = 1
    batch_size: int = 32
    seed: int = 20261104

    def kwargs(self) -> dict:
        output = {"max_new_tokens": self.max_new_tokens, "do_sample": self.do_sample, "num_beams": self.num_beams, "num_return_sequences": self.num_return_sequences}
        if self.do_sample:
            output.update(top_p=self.top_p, temperature=self.temperature)
        return output


def control_assignment(target_authors: Sequence[str], control: str, seed: int, groups: Sequence | None = None, *, share_group_assignment: bool = False) -> list[int] | None:
    """Row index whose style replaces each row (None for zero / correct).

    * ``random``: a row of a different target author, drawn independently.
    * ``swapped``: a fixed author-level derangement (seeded rotation), so all
      rows of author A receive author B's style.
    Rows are only matched within the same ``groups`` value (e.g. the same K),
    so controls never confound the author with the number of references.
    ``share_group_assignment`` fixes the replacement author across K in a
    matched experiment; it requires exactly one row per author in every group.
    """
    if control in {"correct", "zero"}:
        return None
    if control not in {"random", "swapped"}:
        raise ValueError(f"unknown control {control}")
    groups = list(groups) if groups is not None else [0] * len(target_authors)
    if share_group_assignment:
        expected = set(target_authors)
        for group in set(groups):
            members = [a for a, g in zip(target_authors, groups) if g == group]
            if len(members) != len(expected) or set(members) != expected:
                raise ValueError('shared group controls require exactly one row per author in every group')
    output = [None] * len(target_authors)
    for group in sorted(set(groups), key=str):
        rows = [i for i, g in enumerate(groups) if g == group]
        by_author: dict[str, list[int]] = {}
        for i in rows:
            by_author.setdefault(target_authors[i], []).append(i)
        authors = sorted(by_author)
        if len(authors) < 2:
            raise ValueError("style controls need at least two target authors per group")
        rng = random.Random(stable_seed(seed, "control", control, 'shared' if share_group_assignment else group))
        if control == "random":
            ordered_rows = sorted(rows, key=lambda i: target_authors[i]) if share_group_assignment else rows
            for i in ordered_rows:
                candidate_authors = authors if share_group_assignment else by_author
                output[i] = rng.choice([j for a in candidate_authors if a != target_authors[i] for j in by_author[a]])
        else:
            order = authors[:]
            rng.shuffle(order)
            partner = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}
            for i in rows:
                output[i] = by_author[partner[target_authors[i]]][0]
    return output


class TransferSystem:
    def __init__(self, model: StylePrefixT5, tokenizer, encoder: StyleEncoder | None, embedding_cache: EmbeddingCache | None, device: str, dtype=torch.float32, name: str = "system"):
        self.model, self.tokenizer, self.encoder, self.cache = model.eval(), tokenizer, encoder, embedding_cache
        self.device, self.dtype, self.name = device, dtype, name
        # Optional style guidance: {"scale": float, "reference": (style_dim,) tensor}.
        self.guidance: dict | None = None

    @classmethod
    def from_checkpoint(cls, checkpoint: str, *, encoder_spec: dict | None, device: str, dtype=torch.float32, embedding_cache_path: str | None = None, name: str = "system"):
        from transformers import AutoTokenizer
        model, payload = load_checkpoint(checkpoint, device=device)
        tokenizer = AutoTokenizer.from_pretrained(model.config.base_model, revision=model.config.base_revision)
        encoder = build_encoder(encoder_spec, device=device) if encoder_spec and model.projector is not None else None
        cache = EmbeddingCache(embedding_cache_path) if embedding_cache_path else None
        return cls(model, tokenizer, encoder, cache, device, dtype, name)

    # ---------------------------------------------------------------- styles
    def style_vectors(self, reference_sets: Sequence[Sequence[str]]) -> np.ndarray | None:
        if self.model.projector is None:
            return None
        if self.cache is not None:
            keys, vectors = embed_with_cache(self.encoder, self.cache, reference_sets)
            return np.stack([vectors[key] for key in keys])
        return self.encoder.embed_support_sets(reference_sets).numpy()

    def apply_control(self, styles: np.ndarray | None, target_authors: Sequence[str], control: str, seed: int, groups=None) -> np.ndarray | None:
        return apply_style_control(styles, target_authors, control, seed, groups)

    # ------------------------------------------------------------ generation
    @torch.no_grad()
    def generate(self, inputs: Sequence[str], styles: np.ndarray | None, config: GenerationConfig) -> tuple[list[list[str]], dict]:
        outputs, started = [], time.perf_counter()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.device)
        offsets = list(range(0, len(inputs), config.batch_size))
        for batch_index, offset in enumerate(progress(offsets, desc="generate", unit="batch", leave=False)):
            texts = list(inputs[offset:offset + config.batch_size])
            encoded = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=config.max_input_tokens).to(self.device)
            style = torch.from_numpy(styles[offset:offset + config.batch_size]).float().to(self.device) if styles is not None else None
            torch.manual_seed(stable_seed(config.seed, "generate", batch_index))
            if self.device.startswith("cuda"):
                torch.cuda.manual_seed_all(stable_seed(config.seed, "generate", batch_index))
            with (torch.autocast("cuda", dtype=torch.bfloat16) if self.dtype == torch.bfloat16 and self.device.startswith("cuda") else torch.no_grad()):
                extra = {"guidance_scale": self.guidance["scale"], "guidance_reference": self.guidance["reference"]} if self.guidance and style is not None else {}
                generated = self.model.generate(encoded["input_ids"], encoded["attention_mask"], style=style, **config.kwargs(), **extra)
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            r = config.num_return_sequences
            outputs.extend([[text.strip() for text in decoded[i * r:(i + 1) * r]] for i in range(len(texts))])
        seconds = time.perf_counter() - started
        stats = {"seconds": seconds, "seconds_per_input": seconds / max(len(inputs), 1), "generation_config": asdict(config)}
        if self.device.startswith("cuda"):
            stats["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
        return outputs, stats

    def transfer(self, sources: Sequence[str], reference_sets: Sequence[Sequence[str]], config: GenerationConfig | None = None) -> list[list[str]]:
        """Public API for unseen authors: raw references in, rewrites out."""
        return self.generate(sources, self.style_vectors(reference_sets), config or GenerationConfig())[0]
