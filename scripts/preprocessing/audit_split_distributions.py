#!/usr/bin/env python3
"""Report split demographics and bounded near-duplicate candidates."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


def simhash(text: str) -> tuple[int, list[str]]:
    tokens = TOKEN_RE.findall(text.casefold())
    features = [" ".join(tokens[index:index + 3]) for index in range(max(1, len(tokens) - 2))]
    if len(tokens) < 3:
        features = tokens or [""]
    elif len(features) > 16:
        features = [features[round(index * (len(features) - 1) / 15)] for index in range(16)]
    vector = [0] * 64
    for feature in features:
        encoded = feature.encode("utf-8")
        value = zlib.crc32(encoded) | (zlib.crc32(encoded, 0xA5A5A5A5) << 32)
        for bit in range(64):
            vector[bit] += 1 if value & (1 << bit) else -1
    fingerprint = sum((value >= 0) << bit for bit, value in enumerate(vector))
    return fingerprint, tokens


def rows(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bucket", type=int, default=200)
    args = parser.parse_args()
    manifest = list(csv.DictReader((args.data_dir / "authors.csv").open()))
    eligible = [row for row in manifest if row["eligible"] == "1"]
    demographics = {}
    for split in ("train", "validation", "test"):
        subset = [row for row in eligible if row["split"] == split]
        demographics[split] = {
            "authors": len(subset),
            "gender": dict(Counter(row["gender"] for row in subset)),
            "age_band": dict(Counter(row["age_band"] for row in subset)),
            "topic_top10": Counter(row["topic"] for row in subset).most_common(10),
            "usable_posts_mean": sum(int(row["usable_posts"]) for row in subset) / len(subset),
        }

    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    signatures: list[tuple[str, str, int, int, str]] = []
    candidates = []
    saturated_buckets = set()
    examined = 0
    for split in ("train", "validation", "test"):
        for row in rows(args.data_dir / f"{split}.jsonl.gz"):
            fingerprint, tokens = simhash(row["text"])
            preview = row["text"][:300]
            preview_tokens = set(TOKEN_RE.findall(preview.casefold()))
            seen_pairs = set()
            for band in range(4):
                key = (band, (fingerprint >> (band * 16)) & 0xFFFF)
                bucket = buckets[key]
                if len(bucket) >= args.max_bucket:
                    saturated_buckets.add(key)
                for signature_index in bucket:
                    other_split, other_id, other_fp, other_len, other_preview = signatures[signature_index]
                    pair = (other_id, row["post_id"])
                    if other_split == split or pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    if not (0.8 <= len(tokens) / max(1, other_len) <= 1.25):
                        continue
                    distance = (fingerprint ^ other_fp).bit_count()
                    if distance > 3:
                        continue
                    other_preview_tokens = set(TOKEN_RE.findall(other_preview.casefold()))
                    union = preview_tokens | other_preview_tokens
                    jaccard = len(preview_tokens & other_preview_tokens) / max(1, len(union))
                    if jaccard >= 0.9 and len(candidates) < 500:
                        candidates.append({
                            "left_split": other_split, "left_post_id": other_id,
                            "right_split": split, "right_post_id": row["post_id"],
                            "simhash_distance": distance, "token_jaccard": jaccard,
                            "left_preview": other_preview, "right_preview": preview,
                        })
                if len(bucket) < args.max_bucket:
                    bucket.append(len(signatures))
            signatures.append((split, row["post_id"], fingerprint, len(tokens), preview))
            examined += 1
    result = {
        "method": "64-bit SimHash over up to 16 evenly sampled word trigrams; 4x16-bit bands; Hamming<=3; first-300-character token-set Jaccard>=0.9; length ratio 0.8-1.25",
        "scope": "candidate audit, not exhaustive semantic near-duplicate detection",
        "posts_examined": examined,
        "candidate_pairs_retained": len(candidates),
        "candidate_limit": 500,
        "saturated_buckets": len(saturated_buckets),
        "demographics": demographics,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"candidates", "demographics"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
