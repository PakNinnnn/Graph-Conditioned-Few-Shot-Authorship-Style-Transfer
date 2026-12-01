#!/usr/bin/env python
"""Pre-compute frozen style embeddings for episodes/tasks into the shared cache.

Embeddings are computed strictly from ``support_post_ids`` (never the target
or source text).  The cache key is the encoder fingerprint (checkpoint hash +
wrapper/graph schema) plus the ordered support-text hashes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tqdm.auto import tqdm

from style_transfer_v1 import console
from style_transfer_v1.common import deep_merge, guard_output_path, load_config, read_jsonl, resolve_device, resolve_path, sha256_text, write_json
from style_transfer_v1.data import PostStore, load_posts
from style_transfer_v1.encoders import EmbeddingCache, build_encoder, embed_with_cache, embedding_key_from_hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", nargs="+", required=True, help="JSONL files with support_post_ids")
    parser.add_argument("--encoder-checkpoint", help="override config encoder checkpoint")
    parser.add_argument("--encoder-type", choices=["relational_v2", "pan_story"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--report-output", help="fresh summary path for an experiment; refuses to overwrite")
    args = parser.parse_args()
    report_output = guard_output_path(args.report_output) if args.report_output else None
    if report_output is not None and report_output.exists():
        raise SystemExit(f"refusing to overwrite {report_output}")
    config = load_config(args.config)
    spec = dict(config["encoder"])
    if args.encoder_checkpoint:
        spec["checkpoint"] = args.encoder_checkpoint
    if args.encoder_type:
        spec["type"] = args.encoder_type
    rows = [row for path in args.input for row in read_jsonl(path)]
    console.banner("Style embedding pre-computation", inputs=", ".join(console.rel(p) for p in args.input), rows=len(rows), encoder=f"{spec['type']}: {spec.get('run')}")
    console.plan(3)
    console.section("Load support posts")
    splits = sorted({row["split"] for row in rows})
    if "test" in splits:
        raise SystemExit("refusing to embed official test episodes outside the final benchmark")
    posts = {}
    for split in splits:
        posts.update(load_posts(resolve_path(config["data"]["data_dir"]), split))
    store = PostStore(posts)
    support_sets = [store.texts(row["support_post_ids"]) for row in rows]
    for row, texts in zip(rows, support_sets):
        if row.get("support_text_sha256") and [sha256_text(t) for t in texts] != row["support_text_sha256"]:
            raise RuntimeError(f"support text hash mismatch for {row.get('episode_id') or row.get('task_id')}")
    console.kv({"splits": ", ".join(splits), "support hashes verified": True})
    console.section("Encoder")
    device = resolve_device(args.device)
    encoder = build_encoder(spec, device=device)
    console.section("Embeddings")
    embeddings = EmbeddingCache(resolve_path(config["embedding_cache"]))
    unique = list({tuple(texts): texts for texts in support_sets}.values())
    for offset in tqdm(range(0, len(unique), 1024), desc="embedding", unit="chunk"):
        embed_with_cache(encoder, embeddings, unique[offset:offset + 1024], batch_size=args.batch_size)
    keys = [embedding_key_from_hashes(encoder.fingerprint, [sha256_text(t) for t in texts]) for texts in support_sets]
    missing = len(set(keys) - set(embeddings.get_many(list(set(keys)))))
    summary = {"encoder": spec, "fingerprint": encoder.fingerprint, "rows": len(rows), "unique_support_sets": len(unique), "missing_after": missing, "cache": str(embeddings.path), "cache_size": len(embeddings)}
    write_json(report_output or resolve_path(config["output_root"]) / f"cache/embedding_runs/{encoder.fingerprint}.json", summary)
    console.kv({"encoder fingerprint": encoder.fingerprint, "unique support sets": len(unique), "cache entries": len(embeddings), "missing after run": missing})
    console.output(console.rel(embeddings.path), "embedding cache")
    console.summary(missing == 0, "all style embeddings available" if missing == 0 else f"{missing} embeddings missing")


if __name__ == "__main__":
    main()
