#!/usr/bin/env python
"""Q3: freeze a Reddit author-retrieval protocol from the Wegmann CAV DEV split (test split untouched).

Same rules as the Blog development protocol: authors with >= 6 distinct eligible comments; per repeat one
query + 5 nested profile comments (K = 1/3/5 use the first K); 100 candidate profiles per query including
the true author; 3 repeats; seed 20261117. Eligible comment: >= 5 words (comments are short: median 18).
Comments are parsed once into graphs (same builder and vocabulary as the Blog lexical graphs).

NOTE: CAV is the data Wegmann's Style-Embedding was trained on (train split; dev authors are disjoint),
and LUAR was trained on Reddit. Reddit is therefore in-domain for both baselines: report it as such.

    python scripts/preprocessing/prepare_reddit_protocol.py --workers 32
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import multiprocessing as mp
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from style_transfer_v1 import console
from style_transfer_v1.phase_a import load_validation_graphs, save_json

SRC = ROOT / "data/raw/wegmann_cav/dev-45000__subreddits-100-2018_tasks-300000__topic-variable-conversation.tsv"
OUT = ROOT / "artifacts/style_transfer_v1/encoder_q_v1"
SEED, CANDIDATES, REPEATS, MIN_WORDS = 20261117, 100, 3, 5
_W = {}


def _init(vocabulary):
    from style_graphs import load_nlp
    from style_graphs.vocabulary import ViewVocabulary
    torch.set_num_threads(1)
    _W.update(nlp=load_nlp(), vocab=ViewVocabulary.from_dict(vocabulary))


def _parse(item):
    key, text = item
    from style_transfer_v1.graph_text_data import encode_rich_post, rich_post
    doc = _W["nlp"](text)
    g = encode_rich_post(rich_post(doc), _W["vocab"])
    return key, {"x": g.x.numpy().astype(np.float16), "node_id": g.node_id.numpy().astype(np.int16),
                 "edge_index": g.edge_index.numpy().astype(np.int32), "edge_type": g.edge_type.numpy().astype(np.int16),
                 "edge_family": g.edge_family.numpy().astype(np.int8), "tokens": [t.text for t in doc if not t.is_space]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    proto_path, graph_path = OUT / "protocol/reddit_dev_retrieval.json", OUT / "data/reddit_dev_graphs.pt"
    console.banner("Reddit retrieval protocol (CAV dev)", source=SRC.name)
    if proto_path.exists() and graph_path.exists():
        console.summary(True, "already prepared"); return

    console.section("1. Comments per author")
    csv.field_size_limit(1 << 30)
    by = defaultdict(dict)
    with SRC.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for text_key, author_key in (("Anchor (A)", "Author A"), ("Utterance 1 (U1)", "Author U1"), ("Utterance 2 (U2)", "Author U2")):
                t = " ".join(row[text_key].split())
                if len(t.split()) >= MIN_WORDS:
                    by[row[author_key]][hashlib.sha256(t.encode()).hexdigest()] = t
    authors = sorted(a for a, v in by.items() if len(v) >= 6)
    console.kv({"authors in dev": len(by), "authors with >= 6 eligible comments": len(authors)})

    console.section("2. Episodes")
    draws, used = [], {}
    for repeat in range(REPEATS):
        rng = random.Random(f"{SEED}:reddit:posts:{repeat}")
        posts, cands = {}, {}
        for a in authors:
            chosen = rng.sample(sorted(by[a]), 6)
            posts[a] = [{"post_id": f"{a}:{h[:16]}", "text_sha256": h} for h in chosen]
            for h in chosen:
                used[f"{a}:{h[:16]}"] = by[a][h]
        crng = random.Random(f"{SEED}:reddit:candidates:{repeat}")
        for a in authors:
            others = crng.sample([b for b in authors if b != a], CANDIDATES - 1)
            pool = others + [a]
            crng.shuffle(pool)
            cands[a] = pool
        draws.append({"repeat": repeat, "posts": posts, "candidates": cands})
    protocol = {"schema": "q3_reddit_dev_retrieval_v1", "source": SRC.name, "split": "CAV dev (test untouched)", "authors": authors,
                "k_values": [1, 3, 5], "candidate_count": CANDIDATES, "draws": draws, "min_words": MIN_WORDS, "seed": SEED,
                "texts": used, "baseline_caveat": "Wegmann trained on CAV train (authors disjoint from dev); LUAR trained on Reddit"}
    protocol["protocol_sha256"] = hashlib.sha256(repr((authors, [(d["posts"], d["candidates"]) for d in draws])).encode()).hexdigest()
    console.kv({"unique comments": len(used), "protocol sha256": protocol["protocol_sha256"][:16]})

    console.section("3. Parse comments into graphs")
    vocabulary = load_validation_graphs()["vocabulary"]
    from tqdm.auto import tqdm
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(vocabulary,)) as pool:
        graphs = dict(tqdm(pool.imap(_parse, sorted(used.items()), chunksize=64), total=len(used), desc="parse", unit="comment"))
    tokens = [len(g["tokens"]) for g in graphs.values()]
    console.kv({"tokens per comment (mean / median)": f"{np.mean(tokens):.1f} / {np.median(tokens):.0f}"})
    save_json(proto_path, protocol)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "q3_reddit_dev_graphs_v1", "protocol_sha256": protocol["protocol_sha256"], "vocabulary": vocabulary,
                "graphs": graphs, "texts": used}, graph_path)
    console.output(console.rel(proto_path), "protocol"); console.output(console.rel(graph_path), "graphs")
    console.summary(True, f"{len(authors)} authors, {len(used)} comments")


if __name__ == "__main__":
    main()
