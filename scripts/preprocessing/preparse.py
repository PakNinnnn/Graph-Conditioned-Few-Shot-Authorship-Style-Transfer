#!/usr/bin/env python
"""Stage 2 · parse every support text of the given pair files ONCE with a large worker pool into the shared parse cache
(style_transfer_v1/relational_conditioning.ParseCache), so embed_styles.py never parses batch by batch.

    CUDA_VISIBLE_DEVICES="" python scripts/preprocessing/preparse.py --config <config> --input <pairs.jsonl ...> --kind post
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console
from style_transfer_v1.common import load_config, read_jsonl, resolve_path
from style_transfer_v1.data import PostStore, load_posts
from style_transfer_v1.relational_conditioning import ParseCache, parse_texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--kind", choices=["post", "story400"], default="post")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    config = load_config(args.config)
    rows = [r for p in args.input for r in read_jsonl(p)]
    console.banner("Stage 2 · pre-parse support texts", rows=len(rows), kind=args.kind, workers=args.workers)
    started = time.perf_counter()
    posts = {}
    for split in sorted({r["split"] for r in rows}):
        if split == "test":
            raise SystemExit("refusing to parse test supports")
        posts.update(load_posts(resolve_path(config["data"]["data_dir"]), split))
    store = PostStore(posts)
    texts = list(dict.fromkeys(t for r in rows for t in store.texts(r["support_post_ids"])))
    console.kv({"unique support texts": len(texts)})
    parse_texts(texts, args.kind, ParseCache(), workers=args.workers, cap=400)
    console.summary(True, f"{len(texts):,} texts parsed or cached in {console.format_seconds(time.perf_counter() - started)}")


if __name__ == "__main__":
    main()
