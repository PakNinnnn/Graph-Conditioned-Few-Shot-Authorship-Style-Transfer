#!/usr/bin/env python
"""Blog encoder data: up to 8 posts (200-2,000 characters, <= 400 tokens) per training author, parsed into graphs.

The author partition (6,512 fit / 300 internal-dev authors) and the node / edge label vocabulary are the frozen ones of the
reported experiments (assets/). Validation and test posts are never read.

    python scripts/preprocessing/prepare_blog_matched.py --workers 32
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from style_graphs.vocabulary import ViewVocabulary
from style_transfer_v1 import console
from style_transfer_v1.common import load_config, resolve_path
from style_transfer_v1.data import load_posts
from style_transfer_v1.fair_protocol import digest, file_digest, implementation_hashes
from style_transfer_v1.graph_contrastive import build_graphs
from style_transfer_v1.phase_a import MATCHED, load_vocabulary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    console.banner("Blog encoder data (8 posts per author)", output=console.rel(MATCHED))
    if MATCHED.exists():
        console.summary(True, "already prepared"); return
    parts = json.loads((ROOT / "assets/blog_encoder_authors.json").read_text())
    data_dir = resolve_path(load_config(ROOT / "configs/base.json")["data"]["data_dir"])
    posts = load_posts(data_dir, "train", set(parts["fit"]) | set(parts["dev"]))
    selected = [(a, r) for a in sorted(posts) for r in [r for r in posts[a] if 200 <= len(r["text"]) <= 2000][:8]]
    vocabulary = load_vocabulary()
    graphs = build_graphs([r["text"] for _, r in selected], ViewVocabulary.from_dict(vocabulary), max_tokens=400, connectivity="dependency",
                          workers=args.workers, desc="parse")
    built = {}
    for (a, r), graph in zip(selected, graphs):
        if graph is not None:
            built.setdefault(a, []).append({**r, "graph": graph})
    result = {"train": {a: built[a] for a in parts["fit"] if a in built}, "dev": {a: built[a] for a in parts["dev"] if a in built}}
    provenance = {"schema": "matched_blog_data_v1", "source_split": "train", "official_test_authors_used": 0, "implementation": implementation_hashes(),
                  "train_posts_sha256": file_digest(data_dir / "train.jsonl.gz"),
                  "fit_authors": sorted(result["train"]), "internal_dev_authors": sorted(result["dev"]),
                  "post_hashes": {s: {a: [r["text_sha256"] for r in rows] for a, rows in result[s].items()} for s in result}}
    provenance["dataset_sha256"] = digest(provenance)
    MATCHED.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**result, "provenance": provenance, "reference": {"vocabularies": {"syntactic": vocabulary}}}, MATCHED)
    console.kv({s: f"{len(v)} authors / {sum(map(len, v.values()))} posts" for s, v in result.items()})
    console.summary(True, "Blog encoder data written")


if __name__ == "__main__":
    main()
