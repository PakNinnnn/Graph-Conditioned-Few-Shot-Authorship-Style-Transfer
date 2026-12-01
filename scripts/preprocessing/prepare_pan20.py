#!/usr/bin/env python
"""PAN20 fan-fiction (long documents): author-disjoint splits, retrieval protocol, and chunked lexical graphs.

Source: PAN20 authorship-verification LARGE training archive (Zenodo 3724096; open). The restricted PAN test set is
not used: we build our own author-disjoint splits from the training archive (index: profile_pan20.py).

1. Eligibility
   - unique texts (SHA-256); texts carrying two different author labels are dropped;
   - 1,000 <= words <= 10,000 (removes truncated stubs and rare 233k-word outliers; median is 3,897 words);
   - authors with >= 6 eligible texts ("stories").
2. Author-disjoint splits (seed 20261117, shuffled sorted authors):
   - sealed test 800 (ids only; texts are NOT parsed now);
   - validation 800;
   - internal dev 300;
   - fit 4,000 (the remaining eligible authors are recorded as unused).
   Every author keeps 6 stories (seeded choice).
3. Validation protocol (Blog format):
   - 3 draws; per author 1 query story + 5 ordered profile stories; K in {1, 3, 5}; 100 candidates (self + 99 others);
   - cross-fandom track = episodes whose query fandom is absent from all 5 profile fandoms.
4. Text repair (uniform, before parsing): PAN replaced every apostrophe by a double quote (100% of texts).
   A '"' between a letter and s/t/m/re/ve/ll/d ("don"t", "I"m", "Alice"s") is restored to "'"; dialogue quotes are untouched.
5. Parsing: spaCy en_core_web_sm with the Blog graph builder (rich_post + Blog vocabulary, identical node/edge labels).
   - Each story is split into sentence-aligned chunks of <= 400 parser tokens (the Blog post cap). A single sentence
     longer than 400 tokens is cut into 400-token pieces.
   - Each chunk is one lexical graph record (Blog format) plus its position.
6. Outputs (pan20_v1/data/):
   - splits.json; ../protocol/retrieval.json; ../protocol/cross_fandom_track.json;
   - shards/{split}_{i:03d}.pt (500 stories per shard: author, sha, fandom, chunks).

    python scripts/preprocessing/prepare_pan20.py --workers 80
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from style_transfer_v1 import console

RAW = ROOT / "data/pan20_raw/pan20-authorship-verification-training-large"
P = ROOT / "artifacts/style_transfer_v1/pan20_v1"
SEED, MIN_STORIES, STORIES = 20261117, 6, 6
N_TEST, N_VAL, N_DEV, N_FIT = 800, 800, 300, 4000
MIN_WORDS, MAX_WORDS, MAX_TOKENS, SHARD = 1000, 10000, 400, 500
CONTRACTION = re.compile(r'(?<=[A-Za-z])"(?=(?:s|t|m|re|ve|ll|d)\b)')
_W = {}


def repair(text):
    return CONTRACTION.sub("'", text)


def _init(vocabulary):
    from style_graphs import load_nlp
    from style_graphs.vocabulary import ViewVocabulary
    torch.set_num_threads(1)
    nlp = load_nlp()
    nlp.max_length = 2_000_000
    _W.update(nlp=nlp, vocab=ViewVocabulary.from_dict(vocabulary))


def _record(doc):
    from style_transfer_v1.graph_text_data import encode_rich_post, rich_post
    g = encode_rich_post(rich_post(doc), _W["vocab"])
    return {"x": g.x.numpy().astype(np.float16), "node_id": g.node_id.numpy().astype(np.int16),
            "edge_index": g.edge_index.numpy().astype(np.int32), "edge_type": g.edge_type.numpy().astype(np.int16),
            "edge_family": g.edge_family.numpy().astype(np.int8), "tokens": [t.text for t in doc if not t.is_space]}


def _parse(item):
    """story -> list of chunk records (sentence-aligned, <= MAX_TOKENS non-space tokens each)."""
    key, text = item
    doc = _W["nlp"](repair(text))
    spans, cur, cur_n = [], None, 0
    for sent in doc.sents:
        n = sum(not t.is_space for t in sent)
        if n == 0:
            continue
        if n > MAX_TOKENS:                                       # overlong sentence: close the open chunk, cut it
            if cur is not None:
                spans.append(cur); cur, cur_n = None, 0
            toks = [t for t in sent if not t.is_space]
            for i in range(0, len(toks), MAX_TOKENS):
                piece = toks[i:i + MAX_TOKENS]
                spans.append((piece[0].i, piece[-1].i + 1))
            continue
        if cur is not None and cur_n + n <= MAX_TOKENS:
            cur, cur_n = (cur[0], sent.end), cur_n + n
        else:
            if cur is not None:
                spans.append(cur)
            cur, cur_n = (sent.start, sent.end), n
    if cur is not None:
        spans.append(cur)
    chunks = []
    for i, (a, b) in enumerate(spans):
        sub = doc[a:b].as_doc()
        try:
            rec = _record(sub)
        except ValueError:                                       # no dependency/sentence annotation (e.g. punctuation-only piece)
            continue
        rec.update(position=i, of=len(spans))
        chunks.append(rec)
    return key, chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=80)
    ap.add_argument("--smoke", type=int, default=0, help="parse only N stories of the dev split (no outputs)")
    args = ap.parse_args()
    console.banner("PAN20 fan-fiction · splits, protocol, chunked lexical graphs", output=console.rel(P), workers=args.workers)
    if (P / "data/splits.json").exists() and not args.smoke:
        console.summary(True, "already prepared; refusing to overwrite"); return
    started = time.perf_counter()

    console.section("1. Eligibility")
    rows = [json.loads(l) for l in (P / "data/text_index.jsonl").open()]
    authors_of = defaultdict(set)
    for r in rows:
        authors_of[r["sha"]].add(r["author"])
    # the index keeps the first author of a duplicated text; detect conflicts with a second streaming pass
    conflicts = set()
    with (RAW / "pan20-authorship-verification-training-large.jsonl").open() as fp, \
         (RAW / "pan20-authorship-verification-training-large-truth.jsonl").open() as ft:
        first = {r["sha"]: r["author"] for r in rows}
        for lp, lt in zip(fp, ft):
            p, t = json.loads(lp), json.loads(lt)
            for side in (0, 1):
                h = hashlib.sha256(p["pair"][side].encode()).hexdigest()
                if first[h] != t["authors"][side]:
                    conflicts.add(h)
    ok = [r for r in rows if r["sha"] not in conflicts and MIN_WORDS <= r["words"] <= MAX_WORDS]
    by_author = defaultdict(list)
    for r in ok:
        by_author[r["author"]].append(r)
    eligible = sorted(a for a, v in by_author.items() if len(v) >= MIN_STORIES)
    console.kv({"unique texts": len(rows), "author-label conflicts dropped": len(conflicts), f"texts with {MIN_WORDS}-{MAX_WORDS} words": len(ok),
                f"authors with >= {MIN_STORIES} stories": len(eligible)})

    console.section("2. Author-disjoint splits")
    rng = random.Random(SEED)
    order = eligible[:]
    rng.shuffle(order)
    split = {"test": order[:N_TEST], "val": order[N_TEST:N_TEST + N_VAL], "dev": order[N_TEST + N_VAL:N_TEST + N_VAL + N_DEV],
             "fit": order[N_TEST + N_VAL + N_DEV:N_TEST + N_VAL + N_DEV + N_FIT]}
    split["unused"] = order[N_TEST + N_VAL + N_DEV + N_FIT:]
    stories = {}
    for a in order:
        s = sorted(by_author[a], key=lambda r: r["sha"])
        stories[a] = random.Random(f"{SEED}:{a}").sample(s, STORIES)
    console.kv({k: f"{len(v):,} authors" for k, v in split.items()})

    console.section("3. Validation protocol")
    val = split["val"]
    draws, track = [], []
    for rep in range(3):
        r = random.Random(f"{SEED}:draw:{rep}")
        posts, cands = {}, {}
        for a in val:
            s = stories[a][:]
            r.shuffle(s)
            posts[a] = [{"post_id": x["sha"], "fandom": x["fandom"]} for x in s]
            others = r.sample([b for b in val if b != a], 99)
            pool = others + [a]
            r.shuffle(pool)
            cands[a] = pool
            if s[0]["fandom"] not in {x["fandom"] for x in s[1:6]}:
                track.append(f"{rep}:{a}")
        draws.append({"repeat": rep, "posts": posts, "candidates": cands})
    protocol = {"schema": "pan20_retrieval_v1", "split": "validation", "authors": val, "candidate_count": 100, "k_values": [1, 3, 5],
                "query_posts": 1, "profile_posts_max": 5, "seed": SEED, "draws": draws, "official_test_authors_used": 0,
                "unit": "story (PAN20 text, ~3.9k words); post_id = text SHA-256"}
    protocol["protocol_sha256"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    console.kv({"episodes": 3 * len(val), "cross-fandom track episodes": len(track)})

    console.section("4. Parse and chunk (fit, dev, val; test stays sealed)")
    vocabulary = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt", map_location="cpu",
                            weights_only=False)["vocabulary"]
    meta = {r["sha"]: r for r in ok}
    work = {s: [(a, x["sha"]) for a in split[s] for x in stories[a]] for s in ("dev", "val", "fit")}
    if args.smoke:
        work = {"dev": work["dev"][:args.smoke]}
    need = {sha for items in work.values() for _, sha in items}
    texts = {}
    with (RAW / "pan20-authorship-verification-training-large.jsonl").open() as fp:
        for line in fp:
            p = json.loads(line)
            for t in p["pair"]:
                h = hashlib.sha256(t.encode()).hexdigest()
                if h in need and h not in texts:
                    texts[h] = t
            if len(texts) == len(need):
                break
    console.kv({"stories to parse": len(need), "texts found": len(texts)})
    from tqdm import tqdm
    (P / "data/shards").mkdir(parents=True, exist_ok=True)
    n_chunks, n_tok = 0, 0
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(vocabulary,)) as pool:
        for s, items in work.items():
            for i in range(0, len(items), SHARD):
                part = items[i:i + SHARD]
                parsed = dict(tqdm(pool.imap(_parse, [(sha, texts[sha]) for _, sha in part], chunksize=2), total=len(part),
                                   desc=f"{s} shard {i // SHARD}", unit="story", leave=False))
                shard = [{"author": a, "sha": sha, "fandom": meta[sha]["fandom"], "words": meta[sha]["words"], "chunks": parsed[sha]}
                         for a, sha in part]
                n_chunks += sum(len(x["chunks"]) for x in shard)
                n_tok += sum(len(c["tokens"]) for x in shard for c in x["chunks"])
                if args.smoke:
                    c = shard[0]["chunks"]
                    console.kv({"chunks in story 0": len(c), "tokens per chunk": [len(x["tokens"]) for x in c],
                                "first tokens": " ".join(c[0]["tokens"][:40])})
                    continue
                torch.save({"schema": "pan20_chunk_shard_v1", "split": s, "stories": shard}, P / f"data/shards/{s}_{i // SHARD:03d}.pt")
    console.kv({"chunks": n_chunks, "tokens": n_tok, "chunks per story": round(n_chunks / max(1, len(need)), 2)})
    if args.smoke:
        console.summary(True, "smoke parse finished (no outputs)"); return
    (P / "protocol").mkdir(parents=True, exist_ok=True)
    (P / "protocol/retrieval.json").write_text(json.dumps(protocol))
    (P / "protocol/cross_fandom_track.json").write_text(json.dumps({"episodes": track}))
    (P / "data/splits.json").write_text(json.dumps({"seed": SEED, "split": split, "stories": {a: [x["sha"] for x in stories[a]] for a in order},
                                                     "conflicts": sorted(conflicts), "repair": CONTRACTION.pattern}))
    console.summary(True, f"PAN20 prepared in {console.format_seconds(time.perf_counter() - started)}")


if __name__ == "__main__":
    main()
