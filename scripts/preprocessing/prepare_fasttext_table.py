#!/usr/bin/env python
"""Q2: precompute FROZEN fastText vectors for every distinct token surface form in our graphs.

Model: crawl-300d-2M-subword (Bojanowski et al. 2017; Common Crawl 600B tokens). Case-sensitive; tokens
absent from the 2M vocabulary get a vector from their character n-grams (subword model), so misspellings,
elongations and slang are covered. Vectors are never fine-tuned; only the graph's input projection learns.
Tokens: Blog lexical graphs (train-fit, internal-dev, validation protocol) and the Reddit CAV-dev comments.

    python scripts/preprocessing/prepare_fasttext_table.py
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from style_transfer_v1 import console

FT_DIR = ROOT / "data/raw/fasttext"
OUT = ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/fasttext_table.pt"


def main():
    console.banner("frozen fastText token table", model="crawl-300d-2M-subword", output=console.rel(OUT))
    if OUT.exists():
        console.summary(True, "already prepared"); return
    binary = FT_DIR / "crawl-300d-2M-subword.bin"
    if not binary.exists():
        console.section("1. Extract model")
        with zipfile.ZipFile(FT_DIR / "crawl-300d-2M-subword.zip") as z:
            z.extract("crawl-300d-2M-subword.bin", FT_DIR)
    console.section("2. Distinct tokens")
    lex = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1/data/lexical_graphs.pt", map_location="cpu", weights_only=False)
    reddit = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/reddit_dev_graphs.pt", map_location="cpu", weights_only=False)
    tokens = set()
    for split in ("train", "dev"):
        for rows in lex[split].values():
            for r in rows:
                tokens.update(r["tokens"])
    for r in lex["val"].values():
        tokens.update(r["tokens"])
    for r in reddit["graphs"].values():
        tokens.update(r["tokens"])
    p32 = ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt"     # larger Blog manifest (Q2/Q4)
    for rows in torch.load(p32, map_location="cpu", weights_only=False)["train"].values():
        for r in rows:
            tokens.update(r["tokens"])
    tokens = sorted(tokens)
    console.kv({"distinct surface tokens": len(tokens)})
    console.section("3. Vectors")
    import fasttext
    model = fasttext.load_model(str(binary))
    vecs = np.zeros((len(tokens) + 1, 300), np.float16)          # row 0 = non-token nodes
    for i, t in enumerate(tokens, 1):
        vecs[i] = model.get_word_vector(t)
    covered = sum(model.get_word_id(t) != -1 for t in tokens)      # in the 2M vocabulary (else: subword vector)
    console.kv({"in fastText vocabulary": f"{covered:,} ({covered / len(tokens):.1%})", "from subwords only": f"{len(tokens) - covered:,}",
                "mean vector norm": float(np.linalg.norm(vecs[1:].astype(np.float32), axis=1).mean())})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "q2_fasttext_table_v1", "model": "crawl-300d-2M-subword", "tokens": tokens,
                "index": {t: i for i, t in enumerate(tokens, 1)}, "vectors": torch.from_numpy(vecs)}, OUT)
    console.output(console.rel(OUT), "table")
    console.summary(True, f"{len(tokens):,} token vectors")


if __name__ == "__main__":
    main()
