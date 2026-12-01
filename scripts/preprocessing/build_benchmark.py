#!/usr/bin/env python
"""Freeze evaluation episodes.

Track A: published STYLL Reddit splits (``random``/``single``/``diverse``; 15
source x 15 target authors x 16 texts) from the TinyStyler repository.
Track B: our Blog benchmark with the same shape on unseen validation (dev) or
test authors; nested K={1,3,5} reference posts; separate evaluation texts.
The test manifest is written once and marked sealed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console
from style_transfer_v1.common import ARTIFACT_ROOT, environment_manifest, load_config, resolve_path, write_json, write_jsonl
from style_transfer_v1.data import build_transfer_benchmark, eligible_authors, load_posts, styll_to_manifest

sys.path.insert(0, str(Path(__file__).parent))
from build_rewriting_episodes import make_segmenter  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/base.json"))
    parser.add_argument("--benchmark-config", default=str(ROOT / "configs/benchmark.json"))
    parser.add_argument("--track", choices=["A", "B"], required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--shard", choices=["random", "single", "diverse"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--allow-test", action="store_true", help="required to build the sealed test benchmark")
    parser.add_argument("--approximate-tokens", action="store_true")
    args = parser.parse_args()
    config, bench = load_config(args.config), load_config(args.benchmark_config)
    out = ARTIFACT_ROOT / "benchmarks" / args.name
    if (out / "manifest.json").exists():
        raise SystemExit(f"{out} exists; benchmarks are frozen once written")
    if args.track == "A":
        if not args.shard:
            raise SystemExit("--shard is required for Track A")
        path = resolve_path(bench["track_a"]["styll_dir"]) / f"{args.shard}.json"
        manifest = styll_to_manifest(path, args.shard, bench["track_a"]["reference_count"])
    else:
        if args.split == "test" and not args.allow_test:
            raise SystemExit("building the official test benchmark requires --allow-test (do this once, after model selection)")
        data_dir = resolve_path(config["data"]["data_dir"])
        posts = load_posts(data_dir, args.split, eligible_authors(data_dir, args.split, config["data"]["minimum_posts"]))
        settings = bench["track_b"]
        manifest = build_transfer_benchmark(posts, args.split, make_segmenter(config, args.approximate_tokens), source_authors=settings["source_authors"], target_authors=settings["target_authors"], texts_per_author=settings["texts_per_author"], reference_posts=settings["reference_posts"], k_values=settings["k_values"], seed=settings["seed"])
        manifest["sealed"] = args.split == "test"
    manifest["name"] = args.name
    write_json(out / "manifest.json", manifest)
    write_jsonl(out / "sources.jsonl", [{"source_id": f"{author}#{i}", "split": manifest["split"], "source_author": author, "source_text": text} for author, data in sorted(manifest["source_authors"].items()) for i, text in enumerate(data["texts"])])
    write_json(out / "environment.json", environment_manifest(None))
    console.banner(f"Benchmark manifest: {args.name}", track=manifest["track"], split=manifest["split"], sealed=bool(manifest.get("sealed")))
    console.kv({"source authors": len(manifest["source_authors"]), "target authors": len(manifest["target_authors"]), "texts per author": manifest["texts_per_author"],
                "K values": manifest["k_values"], "transformations per K": len(manifest["source_authors"]) * len(manifest["target_authors"]) * manifest["texts_per_author"]})
    console.output(console.rel(out / "manifest.json"))
    console.output(console.rel(out / "sources.jsonl"), "sources to neutralize")
    console.summary(None, "benchmark frozen")


if __name__ == "__main__":
    main()
