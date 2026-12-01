#!/usr/bin/env python
"""Stage 2 (rewriting) on PAN20 long stories: story dataset, decoder episodes and the long-passage benchmark.

Same authors and stories as Stage 1 retrieval (data/shards; the sealed test split is never read):
  PAN fit -> "train" (decoder training episodes), PAN dev -> "dev" (decoder selection), PAN val -> "validation" (benchmark).

1. Story dataset (pipeline format, data/processed/pan20_stories_v1/{split}.jsonl.gz + authors.csv): one row per story with
   the RAW text, so support-set hashes match the Stage 1 shards (the conditioning encoder reuses those parses).
2. Reconstruction episodes (stage1_data/pan_v1/{train,dev}.episodes.jsonl): target = one <= 60-token, <= 4-sentence segment
   of one story (quote-repaired, as in Stage 1 parsing); support = K in {1,3,5} OTHER stories of the same author.
   Neutralise + audit them with the unchanged Blog recipe (neutralize.py, filter_pairs.py).
3. Long-passage benchmark (benchmarks/pan_dev_long_v1): STYLL shape (15 source x 15 target authors, 16 texts) but each
   source author's 16 texts are 16 CONSECUTIVE segments of one story (a ~700-token passage, rewritten segment by segment
   and re-assembled for passage-level metrics); target references are WHOLE stories (nested K = 1/3/5); the target's
   16 evaluation texts are 16 consecutive segments of a sixth story the conditioning never sees.

    CUDA_VISIBLE_DEVICES="" python scripts/preprocessing/build_pan_rewriting_data.py --config configs/pan_s2_base.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/preprocessing"))
sys.path.insert(0, str(ROOT / "scripts/preprocessing"))

import torch

from style_transfer_v1 import console
from style_transfer_v1.common import ARTIFACT_ROOT, load_config, progress, resolve_path, sha256_text, stable_seed, write_json, write_jsonl
from build_rewriting_episodes import make_segmenter
from style_transfer_v1.data import SentenceSegmenter
import prepare_pan20 as pp
from pan_common import P

SPLIT_MAP = {"fit": "train", "dev": "dev", "val": "validation"}
EPISODES = {"train": 8, "dev": 4}
K_VALUES = (1, 3, 5)
BENCH = {"source_authors": 15, "target_authors": 15, "texts_per_author": 16, "reference_posts": 5}


def raw_texts(need):
    texts = {}
    with (pp.RAW / "pan20-authorship-verification-training-large.jsonl").open() as fp:
        for line in fp:
            for t in json.loads(line)["pair"]:
                h = hashlib.sha256(t.encode()).hexdigest()
                if h in need and h not in texts:
                    texts[h] = t
            if len(texts) == len(need):
                break
    assert len(texts) == len(need), "missing raw stories"
    return texts


def write_dataset(out, stories):
    """stories: split -> list of shard rows (author, sha, fandom, words). Returns split -> author -> [post dict]."""
    texts = raw_texts({s["sha"] for rows in stories.values() for s in rows})
    out.mkdir(parents=True, exist_ok=True)
    posts, authors = {}, []
    for split, rows in stories.items():
        by_author = defaultdict(list)
        with gzip.open(out / f"{split}.jsonl.gz", "wt", encoding="utf-8") as fp:
            for s in rows:
                text = texts[s["sha"]]
                assert sha256_text(text) == s["sha"]
                row = {"post_id": f"{s['author']}:{s['sha'][:16]}", "author_id": s["author"], "split": split, "text": text,
                       "fandom": s["fandom"], "words": s["words"]}
                fp.write(json.dumps(row) + "\n")
                by_author[s["author"]].append({"post_id": row["post_id"], "text": text, "text_sha256": s["sha"], "fandom": s["fandom"]})
        for a, ps in by_author.items():
            ps.sort(key=lambda p: p["post_id"])
            authors.append({"author_id": a, "split": split, "eligible": 1, "usable_posts": len(ps)})
        posts[split] = dict(by_author)
    with (out / "authors.csv").open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=["author_id", "split", "eligible", "usable_posts"])
        w.writeheader(); w.writerows(authors)
    return posts


def fix_quote_sentences(sentences):
    """The sentencizer ends a sentence AFTER the opening quote of the next one (`...rooms. "` + `You must...`).
    Move such an unbalanced trailing quote (odd quote count, preceded by sentence-final punctuation) to the next sentence."""
    out = list(sentences)
    for i in range(len(out) - 1):
        s = out[i]
        if s.endswith('"') and s.count('"') % 2 == 1 and s[:-1].rstrip()[-1:] in '.!?…,;:-—)' and len(s[:-1].strip()) > 0:
            out[i] = s[:-1].rstrip()
            out[i + 1] = '"' + out[i + 1].lstrip()
    return [s for s in out if s]


OPENER_GAP = re.compile(r'(^|\s)"\s+(?=\S)')       # a quote after whitespace/start is an opener: no space after it


def fix_quote_segments(segments):
    """Close the gap after opening quotes and move a segment-final opener (`... sooner!" "`) to the next segment."""
    out = [OPENER_GAP.sub(r'\1"', x) for x in segments]
    for i in range(len(out) - 1):
        if re.search(r'(^|\s)"$', out[i]):
            out[i] = out[i][:-1].rstrip()
            out[i + 1] = '"' + out[i + 1]
    if out and re.search(r'(^|\s)"$', out[-1]):
        out[-1] = out[-1][:-1].rstrip()
    return [x for x in out if len(x.split()) >= 1]


class PanSegmenter(SentenceSegmenter):
    """Blog segmenter settings + quote repair at sentence and segment level (fan fiction is dialogue-heavy)."""

    def sentences(self, text):
        return fix_quote_sentences(super().sentences(text))

    def segments(self, text):
        return fix_quote_segments(super().segments(text))


class Segments:
    """Quote-repaired story -> sentence-aligned segments (Blog segmenter settings), memoised per story."""

    def __init__(self, segmenter):
        self.segmenter, self.memo = segmenter, {}

    def __call__(self, post):
        if post["post_id"] not in self.memo:
            self.memo[post["post_id"]] = self.segmenter.segments(pp.repair(post["text"]))
        return self.memo[post["post_id"]]


def episodes(posts_by_author, split, segs, seed):
    rows, skipped = [], defaultdict(int)
    for author in progress(sorted(posts_by_author), desc=f"{split} episodes", unit="author"):
        rng = random.Random(stable_seed(seed, "pan_episode", split, author))
        stories = list(posts_by_author[author])
        rng.shuffle(stories)
        for e in range(EPISODES[split]):
            target = stories[e % len(stories)]
            seg = segs(target)
            if not seg:
                skipped["no_segment"] += 1; continue
            pool = [s for s in stories if s["post_id"] != target["post_id"] and s["text_sha256"] != target["text_sha256"]]
            k = K_VALUES[rng.randrange(len(K_VALUES))]
            if len(pool) < max(K_VALUES):
                skipped["insufficient_support_stories"] += 1; continue
            sup = rng.sample(pool, k)
            i = rng.randrange(len(seg))
            rows.append({"episode_id": f"{split}:{author}:e{e}", "split": split, "author_id": author, "k": k,
                         "support_post_ids": [s["post_id"] for s in sup], "support_text_sha256": [s["text_sha256"] for s in sup],
                         "target_post_id": target["post_id"], "segment_index": i, "segment_count": len(seg),
                         "target_text": seg[i], "episode_seed": seed})
    return rows, dict(skipped)


def benchmark(posts_by_author, segs, seed):
    n = BENCH["texts_per_author"]
    rng = random.Random(stable_seed(seed, "pan_benchmark"))
    authors = sorted(posts_by_author)
    rng.shuffle(authors)
    sources, targets = {}, {}
    for author in authors:
        if len(sources) >= BENCH["source_authors"] and len(targets) >= BENCH["target_authors"]:
            break
        local = random.Random(stable_seed(seed, "pan_benchmark_author", author))
        stories = list(posts_by_author[author])
        local.shuffle(stories)

        def passage(story):
            seg = segs(story)
            if len(seg) < n:
                return None
            start = local.randrange(len(seg) - n + 1)
            return start, seg[start:start + n]

        if len(targets) < BENCH["target_authors"]:
            if len(stories) < BENCH["reference_posts"] + 1:
                continue
            refs, held = stories[:BENCH["reference_posts"]], stories[BENCH["reference_posts"]]
            got = passage(held)
            if got:
                targets[author] = {"reference_post_ids": [s["post_id"] for s in refs], "reference_texts": [s["text"] for s in refs],
                                   "reference_fandoms": [s["fandom"] for s in refs], "evaluation_texts": got[1],
                                   "evaluation_ids": [f"{held['post_id']}#{got[0] + j}" for j in range(n)],
                                   "evaluation_story": held["post_id"], "evaluation_fandom": held["fandom"]}
                continue
        if len(sources) < BENCH["source_authors"]:
            for story in stories:
                got = passage(story)
                if got:
                    sources[author] = {"texts": got[1], "text_ids": [f"{story['post_id']}#{got[0] + j}" for j in range(n)],
                                       "story": story["post_id"], "fandom": story["fandom"], "passage_start": got[0]}
                    break
    if len(sources) < BENCH["source_authors"] or len(targets) < BENCH["target_authors"]:
        raise RuntimeError("not enough eligible PAN validation authors")
    return {"schema_version": 1, "track": "PAN-long", "split": "validation", "seed": seed, "k_values": list(K_VALUES),
            "texts_per_author": n, "passage": "16 consecutive segments of one story", "source_authors": sources, "target_authors": targets}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark-name", default="pan_dev_long_v1")
    args = ap.parse_args()
    config = load_config(args.config)
    data_dir = resolve_path(config["data"]["data_dir"])
    ep_dir = resolve_path(config["output_root"]) / "stage1_data" / config["stage1_data"]["name"]
    bench_dir = ARTIFACT_ROOT / "benchmarks" / args.benchmark_name
    console.banner("Stage 2 · PAN20 long-story rewriting data", dataset=console.rel(data_dir), episodes=console.rel(ep_dir), benchmark=console.rel(bench_dir))
    for path in (ep_dir / "train.episodes.jsonl", bench_dir / "manifest.json"):
        if path.exists():
            raise SystemExit(f"{path} exists; outputs are frozen once written")
    started = time.perf_counter()

    console.section("1. Story dataset (raw texts, Stage 1 splits; test stays sealed)")
    stories = {}
    for s, name in SPLIT_MAP.items():
        stories[name] = [{k: x[k] for k in ("author", "sha", "fandom", "words")}
                         for f in sorted((P / "data/shards").glob(f"{s}_*.pt")) for x in torch.load(f, map_location="cpu", weights_only=False)["stories"]]
    posts = write_dataset(data_dir, stories)
    console.kv({f"{n}: authors / stories": f"{len(posts[n]):,} / {len(stories[n]):,}" for n in posts})

    console.section("2. Decoder reconstruction episodes")
    base = make_segmenter(config)
    segs = Segments(PanSegmenter(base.token_length, max_tokens=base.max_tokens, min_words=base.min_words, max_sentences=base.max_sentences))
    ep_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "dev"):
        rows, skipped = episodes(posts[split], split, segs, config["seed"])
        write_jsonl(ep_dir / f"{split}.episodes.jsonl", rows)
        summary[split] = {"episodes": len(rows), "authors": len({r["author_id"] for r in rows}), "skipped": skipped,
                          "k_counts": {str(k): sum(r["k"] == k for r in rows) for k in K_VALUES}}
        console.kv({f"{split}: episodes": len(rows), f"{split}: authors": summary[split]["authors"], f"{split}: skipped": skipped or "none"})
        console.output(console.rel(ep_dir / f"{split}.episodes.jsonl"))
    write_json(ep_dir / "episodes_summary.json", {"summaries": summary, "segmentation": config["segmentation"], "episodes_per_author": EPISODES})

    console.section("3. Long-passage benchmark (PAN val authors)")
    manifest = benchmark(posts["validation"], segs, config["seed"])
    manifest["name"] = args.benchmark_name
    write_json(bench_dir / "manifest.json", manifest)
    write_jsonl(bench_dir / "sources.jsonl", [{"source_id": f"{a}#{i}", "split": "validation", "source_author": a, "source_text": t}
                                              for a, d in sorted(manifest["source_authors"].items()) for i, t in enumerate(d["texts"])])
    src_words = [sum(len(t.split()) for t in d["texts"]) for d in manifest["source_authors"].values()]
    ref_words = [sum(len(t.split()) for t in d["reference_texts"]) for d in manifest["target_authors"].values()]
    console.kv({"source authors x passage": f"{len(manifest['source_authors'])} x 16 consecutive segments",
                "passage words (mean)": round(sum(src_words) / len(src_words)),
                "target reference words at K=5 (mean)": round(sum(ref_words) / len(ref_words)),
                "transformations per K": 15 * 15 * 16})
    console.output(console.rel(bench_dir / "manifest.json"))
    console.output(console.rel(bench_dir / "sources.jsonl"), "sources to neutralize")
    console.summary(True, f"PAN Stage 2 data built in {console.format_seconds(time.perf_counter() - started)}")


if __name__ == "__main__":
    main()
