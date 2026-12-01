#!/usr/bin/env python
"""Stage 3 · Reddit in-domain data for OUR method (corpus + Stage 1 encoder data), from the Wegmann CAV TRAIN split.

Corpus (same format as data/processed/blog_authorship_v8, so build_rewriting_episodes.py / neutralize.py run unchanged):
  data/processed/reddit_cav_v1/{train,validation}.jsonl.gz + authors.csv + summary.json
  * comments = every distinct utterance of the CAV train TSV (anchor, U1, U2; deduplicated by utterance id)
  * eligible comment: >= 5 words (the rule of our Reddit retrieval protocol, encoder_q_v1/protocol)
  * eligible author: >= 6 eligible comments (the Blog/Reddit protocol minimum)
  * EXCLUDED: every STYLL author (protected lists + all source/target authors of random/single/diverse) and any
    comment whose text equals a STYLL text, so the Reddit test sets stay unseen. CAV dev/test are never read here
    (CAV splits are author-disjoint; CAV dev = our Reddit retrieval protocol).
  * split by author (seed 20261117): 856 validation authors (as Blog), the rest train.
Encoder data (same schema as encoder_q_v1/data/lexical_graphs_p32.pt; same parser + structural vocabulary):
  artifacts/style_transfer_v1/encoder_r_v1/data/lexical_graphs_reddit_p32.pt
  * train = fit authors (train split minus 300 internal-dev authors), up to 32 comments each, rank = corpus order
  * dev   = 300 train-split authors x up to 8 comments (encoder selection, as Blog's internal dev)
  * val   = {} (held-out retrieval = the CAV-dev protocol via evaluate_reddit_retrieval.py)
  * comments over 400 parser tokens dropped (never truncated), as Blog
fastText: unseen Reddit tokens are appended to the shared append-only extension (relational_conditioning.FastTextTable),
so training (train_encoder.py --ft-extended) and Stage 2 conditioning read the same table.

    python scripts/preprocessing/prepare_reddit.py --workers 32
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import multiprocessing as mp
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/preprocessing"))

import torch

from style_transfer_v1 import console
from prepare_lexical_graphs import _init, _parse  # noqa: E402  (same graph builder as every lexical graph file)

SEED, MIN_WORDS, MIN_POSTS, N_VAL, N_DEV, CAP, DEV_CAP, MAX_TOKENS = 20261117, 5, 6, 856, 300, 32, 8, 400
CAV = ROOT / "data/raw/wegmann_cav/train-210000__subreddits-100-2018_tasks-300000__topic-variable-conversation.zip"
STYLL_DIRS = [ROOT / "data/raw/styll"]
CORPUS = ROOT / "data/processed/reddit_cav_v1"
ENC = ROOT / "artifacts/style_transfer_v1/encoder_r_v1/data/lexical_graphs_reddit_p32.pt"
BLOG_LEX = ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt"


def styll_exclusions():
    authors, texts = set(), set()
    for d in STYLL_DIRS:
        p = d / "protected_authors.txt"
        if p.exists():
            authors |= {l.strip() for l in p.read_text().splitlines() if l.strip()}
        for shard in ("random", "single", "diverse"):
            f = d / f"{shard}.json"
            if f.exists():
                j = json.loads(f.read_text())
                for role in ("source_authors", "target_authors"):
                    for a, ts in j[role].items():
                        authors.add(a); texts |= {t.strip() for t in ts}
    return authors, texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    console.banner("Reddit in-domain data (CAV train)", corpus=console.rel(CORPUS), encoder_data=console.rel(ENC))
    if (CORPUS / "summary.json").exists() and ENC.exists():
        console.summary(True, "already prepared"); return

    console.section("1. Read CAV train utterances")
    utt = {}
    with zipfile.ZipFile(CAV) as z, io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t"); next(r)
        for row in r:
            for text, uid, author in ((row[1], row[4], row[7]), (row[2], row[5], row[8]), (row[3], row[6], row[9])):
                utt[uid] = (author, " ".join(text.split()))
    ex_authors, ex_texts = styll_exclusions()
    by = defaultdict(list); dropped = {"styll author": 0, "styll text": 0, "short": 0}
    for uid, (a, t) in sorted(utt.items()):
        if a in ex_authors: dropped["styll author"] += 1; continue
        if t in ex_texts: dropped["styll text"] += 1; continue
        if len(t.split()) < MIN_WORDS: dropped["short"] += 1; continue
        by[a].append({"post_id": f"{a}:{uid}", "text": t})
    eligible = sorted(a for a, v in by.items() if len(v) >= MIN_POSTS)
    console.kv({"utterances": len(utt), **{f"dropped ({k})": v for k, v in dropped.items()},
                "STYLL authors excluded (list)": len(ex_authors), f"authors with >= {MIN_POSTS} comments": len(eligible)})

    console.section("2. Author split + corpus files")
    rng = random.Random(SEED); order = eligible[:]; rng.shuffle(order)
    val = set(order[:N_VAL]); train = [a for a in eligible if a not in val]
    CORPUS.mkdir(parents=True, exist_ok=True)
    for split, authors in (("train", train), ("validation", sorted(val))):
        with gzip.open(CORPUS / f"{split}.jsonl.gz", "wt", encoding="utf-8") as f:
            for a in authors:
                for p in sorted(by[a], key=lambda x: x["post_id"]):
                    f.write(json.dumps({"author_id": a, "post_id": p["post_id"], "split": split, "text": p["text"]}) + "\n")
    with (CORPUS / "authors.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["author_id", "split", "eligible", "usable_posts"])
        for a in eligible:
            w.writerow([a, "validation" if a in val else "train", 1, len(by[a])])
    summary = {"source": CAV.name, "seed": SEED, "min_words": MIN_WORDS, "min_posts": MIN_POSTS, "train_authors": len(train),
               "validation_authors": len(val), "train_posts": sum(len(by[a]) for a in train), "validation_posts": sum(len(by[a]) for a in val),
               "excluded": dropped, "styll_authors_listed": len(ex_authors)}
    (CORPUS / "summary.json").write_text(json.dumps(summary, indent=2))
    console.kv({k: v for k, v in summary.items() if k.endswith(("authors", "posts"))})

    console.section("3. Encoder data (same parser + vocabulary as the Blog lexical graphs)")
    dev_authors = set(sorted(train, key=lambda a: random.Random(f"{SEED}:dev:{a}").random())[:N_DEV])
    fit = [a for a in train if a not in dev_authors]
    items = [(("train", a, rank), p) for a in fit for rank, p in enumerate(sorted(by[a], key=lambda x: x["post_id"])[:CAP])]
    items += [(("dev", a, rank), p) for a in sorted(dev_authors) for rank, p in enumerate(sorted(by[a], key=lambda x: x["post_id"])[:DEV_CAP])]
    blog = torch.load(BLOG_LEX, map_location="cpu", weights_only=False)
    from tqdm.auto import tqdm
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(blog["vocabulary"],)) as pool:
        parsed = dict(tqdm(pool.imap(_parse, [(k, p["text"]) for k, p in items], chunksize=64), total=len(items), desc="parse", unit="comment"))
    out = {"schema": "s3_reddit_lexical_graphs_p32_v1", "protocol_sha256": None, "vocabulary": blog["vocabulary"], "train": {}, "dev": {}, "val": {}}
    too_long = 0
    for (split, a, rank), p in items:
        rec = parsed[(split, a, rank)]
        if len(rec["tokens"]) > MAX_TOKENS:
            too_long += 1; continue
        out[split].setdefault(a, []).append({**rec, "post_id": p["post_id"], **({"rank": rank} if split == "train" else {})})
    ENC.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, ENC)
    console.kv({"fit authors": len(out["train"]), "fit comments": sum(map(len, out["train"].values())),
                "dev authors": len(out["dev"]), "dev comments": sum(map(len, out["dev"].values())), f"dropped (> {MAX_TOKENS} tokens)": too_long})

    console.section("4. fastText coverage (shared append-only extension)")
    from style_transfer_v1.relational_conditioning import FastTextTable
    ft = FastTextTable(); before = len(ft.index)
    added = ft.cover(t for s in ("train", "dev") for rows in out[s].values() for r in rows for t in r["tokens"])
    console.kv({"table rows before": before, "tokens appended": added})
    console.summary(True, f"Reddit corpus ({len(train)} train / {len(val)} validation authors) + encoder data written")


if __name__ == "__main__":
    main()
