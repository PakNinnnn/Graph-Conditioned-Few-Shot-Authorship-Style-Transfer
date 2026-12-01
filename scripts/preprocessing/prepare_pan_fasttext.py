#!/usr/bin/env python
"""PAN20: frozen fastText vectors for every distinct token surface form in the parsed PAN chunks (fit, dev, val shards).
Same model and convention as the Blog table (prepare_fasttext_table.py): crawl-300d-2M-subword, case-sensitive,
subword vectors for out-of-vocabulary tokens, row 0 = non-token nodes. Vectors are never fine-tuned.

    python scripts/preprocessing/prepare_pan_fasttext.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from style_transfer_v1 import console

BINARY = ROOT / "data/raw/fasttext/crawl-300d-2M-subword.bin"
P = ROOT / "artifacts/style_transfer_v1/pan20_v1/data"
OUT = P / "fasttext_table.pt"


def main():
    console.banner("PAN20 · frozen fastText token table", model="crawl-300d-2M-subword", output=console.rel(OUT))
    if OUT.exists():
        console.summary(True, "already prepared"); return
    console.section("1. Distinct tokens")
    tokens = set()
    shards = sorted((P / "shards").glob("*.pt"))
    for s in shards:
        for story in torch.load(s, map_location="cpu", weights_only=False)["stories"]:
            for c in story["chunks"]:
                tokens.update(c["tokens"])
    tokens = sorted(tokens)
    console.kv({"shards": len(shards), "distinct surface tokens": len(tokens)})
    console.section("2. Vectors")
    import fasttext
    model = fasttext.load_model(str(BINARY))
    vecs = np.zeros((len(tokens) + 1, 300), np.float16)
    for i, t in enumerate(tokens, 1):
        vecs[i] = model.get_word_vector(t)
    covered = sum(model.get_word_id(t) != -1 for t in tokens)
    console.kv({"in fastText vocabulary": f"{covered:,} ({covered / len(tokens):.1%})", "from subwords only": f"{len(tokens) - covered:,}"})
    torch.save({"schema": "pan20_fasttext_table_v1", "model": "crawl-300d-2M-subword", "tokens": tokens,
                "index": {t: i for i, t in enumerate(tokens, 1)}, "vectors": torch.from_numpy(vecs)}, OUT)
    console.output(console.rel(OUT), "table")
    console.summary(True, f"{len(tokens):,} token vectors")


if __name__ == "__main__":
    main()
