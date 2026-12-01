#!/usr/bin/env python
"""PAN20 fan-fiction (large training archive): profile + deduplicated text index (no texts are modified or written).

Streams pairs.jsonl and truth.jsonl together (same order), deduplicates texts by SHA-256, and records per unique text:
author, fandom, length, and where to find it (line number in pairs.jsonl, side 0/1). Prints the statistics that decide
the retrieval protocol (stories per author, fandoms, lengths, line breaks / dialogue markers).

    python scripts/preprocessing/profile_pan20.py
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data/pan20_raw/pan20-authorship-verification-training-large"
OUT = Path(__file__).resolve().parents[2] / "artifacts/style_transfer_v1/pan20_v1/data/text_index.jsonl"


def main():
    if OUT.exists():
        print("index exists; refusing to overwrite"); return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen, rows = {}, []
    n_pairs = n_same = 0
    newline_texts = quote_texts = 0
    with open(RAW / "pan20-authorship-verification-training-large.jsonl") as fp, \
         open(RAW / "pan20-authorship-verification-training-large-truth.jsonl") as ft:
        for line_no, (lp, lt) in enumerate(zip(fp, ft)):
            p, t = json.loads(lp), json.loads(lt)
            assert p["id"] == t["id"]
            n_pairs += 1; n_same += bool(t["same"])
            for side in (0, 1):
                text = p["pair"][side]
                h = hashlib.sha256(text.encode()).hexdigest()
                if h in seen:
                    if seen[h] != t["authors"][side]:
                        print(f"WARNING: text {h[:12]} with two authors"); 
                    continue
                seen[h] = t["authors"][side]
                newline_texts += "\n" in text
                quote_texts += text.count('"') >= 4
                rows.append({"sha": h, "author": t["authors"][side], "fandom": p["fandoms"][side], "chars": len(text),
                             "words": len(text.split()), "newlines": text.count("\n"), "line": line_no, "side": side})
            if line_no % 50000 == 0:
                print(f"  {line_no:,} pairs, {len(rows):,} unique texts", flush=True)
    with OUT.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    per_author = collections.Counter(r["author"] for r in rows)
    fandoms_per_author = collections.defaultdict(set)
    for r in rows:
        fandoms_per_author[r["author"]].add(r["fandom"])
    dist = collections.Counter(min(c, 10) for c in per_author.values())
    words = sorted(r["words"] for r in rows)
    q = lambda f: words[int(f * (len(words) - 1))]
    print(f"pairs {n_pairs:,} (same-author {n_same:,}); unique texts {len(rows):,}; authors {len(per_author):,}; "
          f"fandoms {len({r['fandom'] for r in rows}):,}")
    print("stories per author (10 = 10+):", dict(sorted(dist.items())))
    for k in (2, 3, 4, 6):
        a = [x for x, c in per_author.items() if c >= k]
        print(f"  authors with >= {k} stories: {len(a):,}; of them with >= 2 fandoms: {sum(len(fandoms_per_author[x]) >= 2 for x in a):,}")
    print(f"words per text: min {words[0]}, 5% {q(.05)}, median {q(.5)}, 95% {q(.95)}, max {words[-1]}")
    print(f"texts with any newline: {newline_texts:,} ({newline_texts / len(rows):.1%}); with >= 4 double quotes: {quote_texts / len(rows):.1%}")
    print(f"index -> {OUT}")


if __name__ == "__main__":
    main()
