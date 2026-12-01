#!/usr/bin/env python3
"""Independent integrity checks for processed Blog Authorship outputs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)


def token_hash(text: str) -> str:
    identity = " ".join(TOKEN_RE.findall(unicodedata.normalize("NFC", text).casefold()))
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def records(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            required = {
                "author_id", "post_id", "text", "split", "text_sha256",
                "non_english_fraction", "ambiguous_language_fraction",
                "quoted_character_fraction",
            }
            if not required <= row.keys():
                raise AssertionError(f"{path}:{line_number}: missing {required - row.keys()}")
            yield row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    split_authors, split_hashes, split_token_hashes, counts = {}, {}, {}, Counter()
    for split in ("train", "validation", "test"):
        authors, hashes, token_hashes, post_ids = set(), set(), set(), set()
        for row in records(args.data_dir / f"{split}.jsonl.gz"):
            assert row["split"] == split
            assert row["text"].strip()
            assert 0 <= row["non_english_fraction"] <= 0.2
            assert 0 <= row["ambiguous_language_fraction"] <= 1
            assert 0 <= row["quoted_character_fraction"] <= 0.5
            assert row["post_id"] not in post_ids
            post_ids.add(row["post_id"])
            authors.add(row["author_id"])
            hashes.add(row["text_sha256"])
            token_hashes.add(token_hash(row["text"]))
            counts[split] += 1
        split_authors[split], split_hashes[split] = authors, hashes
        split_token_hashes[split] = token_hashes
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for left, right in pairs:
        assert not split_authors[left] & split_authors[right], f"author leakage: {left}/{right}"
        assert not split_hashes[left] & split_hashes[right], f"text leakage: {left}/{right}"
        assert not split_token_hashes[left] & split_token_hashes[right], f"token-sequence leakage: {left}/{right}"
    manifest = list(csv.DictReader((args.data_dir / "authors.csv").open()))
    eligible = [row for row in manifest if row["eligible"] == "1"]
    assert all(int(row["usable_posts"]) >= 10 for row in eligible)
    assert Counter(row["split"] for row in eligible) == Counter({key: len(value) for key, value in split_authors.items()})
    print(json.dumps({"status": "passed", "posts": counts, "authors": {key: len(value) for key, value in split_authors.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
