#!/usr/bin/env python
"""Build author-balanced Stage I reconstruction episodes (no paraphrasing yet).

Writes ``artifacts/style_transfer_v1/stage1_data/<name>/{train,validation}.episodes.jsonl``.
Validation episodes use unseen validation authors; test authors are never read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console
from style_transfer_v1.common import config_hash, environment_manifest, guard_output_path, load_config, resolve_path, write_json, write_jsonl
from style_transfer_v1.data import EpisodeConfig, SentenceSegmenter, build_reconstruction_episodes, eligible_authors, load_posts


def make_segmenter(config: dict, approximate: bool = False) -> SentenceSegmenter:
    settings = config["segmentation"]
    if approximate:
        length = lambda text: int(len(text.split()) * 1.35) + 1  # offline smoke tests only
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(settings["tokenizer"])
        length = lambda text: len(tokenizer(text, add_special_tokens=True, verbose=False)["input_ids"])
    return SentenceSegmenter(length, max_tokens=settings["max_tokens"], min_words=settings["min_words"], max_sentences=settings["max_sentences"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], choices=["train", "validation"])
    parser.add_argument("--approximate-tokens", action="store_true", help="word-count token proxy (smoke tests)")
    parser.add_argument("--max-authors", type=int, help="override for smoke tests")
    args = parser.parse_args()
    config = load_config(args.config)
    stage = config["stage1_data"]
    output = guard_output_path(Path(config["output_root"]) / "stage1_data" / stage["name"])
    data_dir = resolve_path(config["data"]["data_dir"])
    console.banner("Stage I episode builder", config=args.config, dataset=console.rel(data_dir), output=console.rel(output),
                   segmentation=f"<= {config['segmentation']['max_tokens']} tokens, <= {config['segmentation']['max_sentences']} sentences, >= {config['segmentation']['min_words']} words" + (" (approximate tokens)" if args.approximate_tokens else ""))
    segmenter = make_segmenter(config, args.approximate_tokens)
    summaries = {}
    console.plan(len(args.splits))
    for split in args.splits:
        console.section(f"{split} split")
        authors = eligible_authors(data_dir, split, config["data"]["minimum_posts"])
        posts = load_posts(data_dir, split, authors)
        episode_config = EpisodeConfig(k_values=tuple(stage["k_values"]), episodes_per_author=stage[split]["episodes_per_author"], max_authors=args.max_authors or stage[split]["max_authors"], seed=config["seed"],
                                       strip_link_markers=stage.get("strip_link_markers", False))
        episodes, summary = build_reconstruction_episodes(posts, split, segmenter, episode_config)
        write_jsonl(output / f"{split}.episodes.jsonl", episodes)
        summaries[split] = summary
        console.kv({"eligible authors": len(authors), "authors sampled": summary["authors_requested"], "authors with episodes": summary["authors_with_episodes"],
                    "episodes": summary["episodes"], "episodes per author": episode_config.episodes_per_author, "link markers in targets": "removed" if episode_config.strip_link_markers else "kept", "K counts": summary["k_counts"], "skipped": summary["skipped"] or "none"})
        console.output(console.rel(output / f"{split}.episodes.jsonl"))
    write_json(output / "episodes_summary.json", {"summaries": summaries, "config_hash": config_hash(config), "segmentation": config["segmentation"], "approximate_tokens": args.approximate_tokens, "environment": environment_manifest(None, [data_dir / f"{s}.jsonl.gz" for s in args.splits])})
    console.summary(None, f"{sum(s['episodes'] for s in summaries.values())} episodes written")


if __name__ == "__main__":
    main()
