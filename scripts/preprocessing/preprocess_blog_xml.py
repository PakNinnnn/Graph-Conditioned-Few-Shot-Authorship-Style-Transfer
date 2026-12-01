#!/usr/bin/env python3
"""Clean, globally deduplicate, and author-split the Blog Authorship XML corpus."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import math
import multiprocessing
import random
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterator

from lingua import Language, LanguageDetectorBuilder

POST_RE = re.compile(r"<post>(.*?)</post>", re.IGNORECASE | re.DOTALL)
DATE_RE = re.compile(r"<date>(.*?)</date>", re.IGNORECASE | re.DOTALL)
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)
ALPHA_RE = re.compile(r"[^\W\d_]", re.UNICODE)
SPACE_RE = re.compile(r"\s+")
TAG_RE = re.compile(r"</?[A-Za-z][^>]{0,200}>")
QUOTE_PATTERNS = (
    re.compile(r'"(.*?)"', re.DOTALL),
    re.compile(r"“(.*?)”", re.DOTALL),
    re.compile(r"„(.*?)“", re.DOTALL),
    re.compile(r"‘(.*?)’", re.DOTALL),
    re.compile(r"«(.*?)»", re.DOTALL),
    re.compile(r"「(.*?)」", re.DOTALL),
    re.compile(r"『(.*?)』", re.DOTALL),
)
_CONTENT_DETECTOR = None
_CONTENT_LANGUAGE_POLICY: dict[str, object] = {}


def initialize_content_worker(language_policy: dict[str, object]) -> None:
    global _CONTENT_DETECTOR, _CONTENT_LANGUAGE_POLICY
    _CONTENT_LANGUAGE_POLICY = language_policy
    languages = [getattr(Language, name) for name in language_policy["candidate_languages"]]
    builder = LanguageDetectorBuilder.from_languages(*languages)
    if language_policy.get("accuracy_mode") == "low":
        builder = builder.with_low_accuracy_mode()
    _CONTENT_DETECTOR = builder.build()


def detect_content_worker(item: tuple[str, str]) -> tuple[str, float, float, float]:
    post_id, text = item
    policy = _CONTENT_LANGUAGE_POLICY
    foreign, ambiguous = non_english_fraction(
        text,
        _CONTENT_DETECTOR,
        int(policy["minimum_chunk_words"]),
        float(policy["minimum_confidence"]),
        float(policy["minimum_margin"]),
        int(policy["maximum_chunks"]),
    )
    return post_id, foreign, ambiguous, quoted_character_fraction(text)


def parse_filename(path: Path) -> dict[str, str]:
    parts = path.stem.split(".", 4)
    if len(parts) != 5 or not parts[0].isdigit():
        raise ValueError(f"Invalid corpus filename: {path.name}")
    return dict(zip(("author_id", "gender", "age", "topic", "sign"), parts))


def normalized_identity(text: str) -> str:
    return SPACE_RE.sub(" ", unicodedata.normalize("NFC", html.unescape(text))).strip().casefold()


def clean_text(text: str) -> str:
    """Preserve case/punctuation while normalizing encoding, entities, and whitespace."""
    text = unicodedata.normalize("NFC", html.unescape(text)).replace("\ufffd", "")
    # The source is pseudo-XML and normally has no inner markup. Remove any
    # residual HTML-like tags but retain their surrounding textual content.
    text = TAG_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def parse_date(value: str) -> tuple[str | None, int]:
    value = SPACE_RE.sub(" ", value).strip()
    for fmt in ("%d,%B,%Y", "%d,%b,%Y"):
        try:
            parsed = datetime.strptime(value, fmt)
            return parsed.date().isoformat(), parsed.date().toordinal()
        except ValueError:
            pass
    return None, 4_000_000


def iter_posts(input_dir: Path) -> Iterator[dict[str, object]]:
    for path in sorted(input_dir.glob("*.xml")):
        metadata = parse_filename(path)
        source = path.read_bytes().decode("utf-8", errors="replace")
        posts, dates = POST_RE.findall(source), DATE_RE.findall(source)
        if len(posts) != len(dates):
            raise ValueError(f"Date/post mismatch in {path.name}: {len(dates)} != {len(posts)}")
        for source_index, (original, raw_date) in enumerate(zip(posts, dates)):
            date, date_order = parse_date(raw_date)
            post_id = f"{metadata['author_id']}:{source_index:05d}"
            yield {
                **metadata, "post_id": post_id, "source_file": path.name,
                "source_index": source_index, "date": date, "raw_date": raw_date.strip(),
                "date_order": date_order, "original_text": original,
            }


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def token_sequence_identity(text: str) -> str:
    """Conservative fuzzy identity: ignore case, punctuation, and whitespace only."""
    return " ".join(WORD_RE.findall(unicodedata.normalize("NFC", html.unescape(text)).casefold()))


def quoted_character_fraction(text: str) -> float:
    """Fraction of non-whitespace characters inside paired quotation marks."""
    total = sum(not char.isspace() for char in text)
    spans: list[tuple[int, int]] = []
    for pattern in QUOTE_PATTERNS:
        spans.extend(match.span(1) for match in pattern.finditer(text))
    spans.sort()
    merged: list[list[int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    quoted = sum(sum(not char.isspace() for char in text[start:end]) for start, end in merged)
    return quoted / max(1, total)


def non_english_fraction(
    text: str,
    detector,
    chunk_words: int,
    minimum_confidence: float,
    minimum_margin: float,
    maximum_chunks: int | None = None,
) -> tuple[float, float]:
    """Return confidently non-English and ambiguous word fractions."""
    words = WORD_RE.findall(text)
    if maximum_chunks:
        chunk_words = max(chunk_words, math.ceil(len(words) / maximum_chunks))
    non_english = ambiguous = 0
    for start in range(0, len(words), chunk_words):
        chunk = words[start:start + chunk_words]
        confidence = detector.compute_language_confidence_values(" ".join(chunk))
        if not confidence:
            ambiguous += len(chunk)
            continue
        top = confidence[0]
        runner_up = confidence[1].value if len(confidence) > 1 else 0.0
        if top.value < minimum_confidence or top.value - runner_up < minimum_margin:
            ambiguous += len(chunk)
        elif top.language != Language.ENGLISH:
            non_english += len(chunk)
    denominator = max(1, len(words))
    return non_english / denominator, ambiguous / denominator


def age_band(age: str) -> str:
    value = int(age)
    if 13 <= value <= 17:
        return "13-17"
    if 23 <= value <= 27:
        return "23-27"
    return "33-48"


def allocate_splits(authors: list[dict[str, object]], ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Deterministically stratify whole authors by age band and gender."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in authors:
        groups[(str(row["age_band"]), str(row["gender"]))].append(str(row["author_id"]))
    assignment: dict[str, str] = {}
    for stratum in sorted(groups):
        values = sorted(groups[stratum], key=int)
        rng = random.Random(f"{seed}:{stratum[0]}:{stratum[1]}")
        rng.shuffle(values)
        n = len(values)
        n_train = round(n * ratios["train"])
        n_validation = round(n * ratios["validation"])
        if n_train + n_validation > n:
            n_validation = n - n_train
        for index, author in enumerate(values):
            split = "train" if index < n_train else "validation" if index < n_train + n_validation else "test"
            assignment[author] = split
    return assignment


def open_jsonl(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8", newline="\n", compresslevel=6)


def build_database(input_dir: Path, database: Path, original_output: Path) -> dict[str, int]:
    database.parent.mkdir(parents=True, exist_ok=True)
    database.unlink(missing_ok=True)
    connection = sqlite3.connect(database)
    connection.executescript("""
        PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
        CREATE TABLE posts (
          post_id TEXT PRIMARY KEY, author_id TEXT NOT NULL, gender TEXT NOT NULL,
          age TEXT NOT NULL, topic TEXT NOT NULL, sign TEXT NOT NULL, date TEXT,
          date_order INTEGER NOT NULL, source_index INTEGER NOT NULL,
          text_hash TEXT NOT NULL, token_hash TEXT NOT NULL, word_count INTEGER NOT NULL,
          alpha_fraction REAL NOT NULL, blank INTEGER NOT NULL,
          replacement_character INTEGER NOT NULL, residual_markup INTEGER NOT NULL
        );
        CREATE INDEX idx_posts_hash ON posts(text_hash);
        CREATE INDEX idx_posts_author ON posts(author_id);
    """)
    counters = Counter()
    batch = []
    with open_jsonl(original_output) as original_stream:
        for record in iter_posts(input_dir):
            original = str(record.pop("original_text"))
            identity = normalized_identity(original)
            cleaned = clean_text(original)
            words = WORD_RE.findall(cleaned)
            nonspace = sum(not char.isspace() for char in cleaned)
            alpha_fraction = len(ALPHA_RE.findall(cleaned)) / max(1, nonspace)
            text_hash = stable_hash(identity)
            token_hash = stable_hash(token_sequence_identity(original))
            original_stream.write(json.dumps({**record, "original_text": original}, ensure_ascii=False) + "\n")
            batch.append((
                record["post_id"], record["author_id"], record["gender"], record["age"],
                record["topic"], record["sign"], record["date"], record["date_order"],
                record["source_index"], text_hash, token_hash, len(words), alpha_fraction,
                int(not identity), int("\ufffd" in original), int(bool(TAG_RE.search(original))),
            ))
            counters["posts"] += 1
            counters["replacement_character"] += int("\ufffd" in original)
            counters["residual_markup"] += int(bool(TAG_RE.search(original)))
            if len(batch) >= 5000:
                connection.executemany("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
                connection.commit()
                batch.clear()
        if batch:
            connection.executemany("INSERT INTO posts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", batch)
            connection.commit()
    return {**counters, "connection": connection}  # type: ignore[dict-item]


def classify(
    connection: sqlite3.Connection,
    minimum: int,
    maximum: int,
    min_alpha: float,
    confirmed_near_duplicates: set[str] | None = None,
) -> Counter:
    connection.executescript("""
        ALTER TABLE posts ADD COLUMN decision TEXT;
        ALTER TABLE posts ADD COLUMN rejection_reasons TEXT;
        CREATE TEMP TABLE cross_author_hashes AS
          SELECT text_hash FROM posts GROUP BY text_hash HAVING COUNT(DISTINCT author_id) > 1;
        CREATE INDEX idx_cross_hash ON cross_author_hashes(text_hash);
        UPDATE posts SET decision='quarantine_cross_author_duplicate',
          rejection_reasons='cross_author_duplicate'
          WHERE text_hash IN (SELECT text_hash FROM cross_author_hashes);
        CREATE TEMP TABLE cross_author_token_hashes AS
          SELECT token_hash FROM posts GROUP BY token_hash HAVING COUNT(DISTINCT author_id) > 1;
        CREATE INDEX idx_cross_token_hash ON cross_author_token_hashes(token_hash);
        UPDATE posts SET decision='quarantine_cross_author_token_duplicate',
          rejection_reasons='cross_author_token_sequence_duplicate'
          WHERE decision IS NULL AND token_hash IN (SELECT token_hash FROM cross_author_token_hashes);
    """)
    if confirmed_near_duplicates:
        connection.executemany(
            "UPDATE posts SET decision='quarantine_confirmed_near_duplicate', "
            "rejection_reasons='confirmed_near_duplicate' WHERE decision IS NULL AND post_id=?",
            ((post_id,) for post_id in sorted(confirmed_near_duplicates)),
        )
    connection.executescript("""
        CREATE TEMP TABLE within_keep AS
          SELECT post_id FROM (
            SELECT post_id, ROW_NUMBER() OVER (
              PARTITION BY text_hash ORDER BY date_order, source_index, post_id
            ) AS duplicate_rank
            FROM posts WHERE decision IS NULL
          ) WHERE duplicate_rank=1;
        UPDATE posts SET decision='remove_within_author_duplicate',
          rejection_reasons='within_author_duplicate'
          WHERE decision IS NULL AND post_id NOT IN (SELECT post_id FROM within_keep);
    """)
    rows = connection.execute(
        "SELECT post_id, blank, word_count, alpha_fraction, replacement_character FROM posts WHERE decision IS NULL"
    ).fetchall()
    updates = []
    for post_id, blank, words, alpha, replacement in rows:
        reasons = []
        if blank:
            reasons.append("blank")
        if words < minimum:
            reasons.append("too_short")
        if words > maximum:
            reasons.append("too_long")
        if alpha < min_alpha:
            reasons.append("low_alpha_fraction")
        if replacement:
            reasons.append("encoding_replacement")
        decision = "usable" if not reasons else "rejected_quality"
        updates.append((decision, ";".join(reasons), post_id))
    connection.executemany("UPDATE posts SET decision=?, rejection_reasons=? WHERE post_id=?", updates)
    connection.commit()
    return Counter(dict(connection.execute("SELECT decision, COUNT(*) FROM posts GROUP BY decision").fetchall()))


def apply_language_and_quotation_filters(
    connection: sqlite3.Connection,
    input_dir: Path,
    language_policy: dict[str, object],
    quotation_policy: dict[str, object],
) -> Counter:
    """Apply content-origin filters after dedup/basic quality, before eligibility."""
    connection.executescript("""
        ALTER TABLE posts ADD COLUMN non_english_fraction REAL;
        ALTER TABLE posts ADD COLUMN ambiguous_language_fraction REAL;
        ALTER TABLE posts ADD COLUMN quoted_character_fraction REAL;
    """)
    usable_ids = {row[0] for row in connection.execute("SELECT post_id FROM posts WHERE decision='usable'")}
    content_items = []
    for record in iter_posts(input_dir):
        post_id = str(record["post_id"])
        if post_id in usable_ids:
            content_items.append((post_id, clean_text(str(record["original_text"]))))
    counters = Counter()
    updates = []
    context = multiprocessing.get_context("fork")
    with context.Pool(
        processes=int(language_policy["workers"]),
        initializer=initialize_content_worker,
        initargs=(language_policy,),
    ) as pool:
        results = pool.imap(detect_content_worker, content_items, chunksize=100)
        for index, (post_id, foreign_fraction, ambiguous_fraction, quoted_fraction) in enumerate(results, 1):
            reasons = []
            if foreign_fraction > float(language_policy["maximum_non_english_fraction"]):
                reasons.append("non_english_fraction")
                counters["non_english_fraction"] += 1
            if quoted_fraction > float(quotation_policy["maximum_quoted_fraction"]):
                reasons.append("quote_heavy")
                counters["quote_heavy"] += 1
            decision = "rejected_content" if reasons else "usable"
            updates.append((foreign_fraction, ambiguous_fraction, quoted_fraction, decision, ";".join(reasons), post_id))
            if len(updates) >= 5000:
                connection.executemany(
                    "UPDATE posts SET non_english_fraction=?, ambiguous_language_fraction=?, "
                    "quoted_character_fraction=?, decision=?, rejection_reasons=? WHERE post_id=?",
                    updates,
                )
                connection.commit()
                updates.clear()
            if index % 50_000 == 0:
                print(f"content-filter evaluated {index:,}/{len(content_items):,} posts", flush=True)
    if updates:
        connection.executemany(
            "UPDATE posts SET non_english_fraction=?, ambiguous_language_fraction=?, "
            "quoted_character_fraction=?, decision=?, rejection_reasons=? WHERE post_id=?",
            updates,
        )
        connection.commit()
    counters["evaluated"] = len(usable_ids)
    counters["rejected_content"] = connection.execute(
        "SELECT COUNT(*) FROM posts WHERE decision='rejected_content'"
    ).fetchone()[0]
    return counters


def author_table(connection: sqlite3.Connection) -> list[dict[str, object]]:
    query = """
      SELECT author_id, MIN(gender), MIN(age), MIN(topic), MIN(sign),
             COUNT(*), SUM(CASE WHEN decision='usable' THEN 1 ELSE 0 END)
      FROM posts GROUP BY author_id ORDER BY CAST(author_id AS INTEGER)
    """
    return [
        {"author_id": row[0], "gender": row[1], "age": row[2], "age_band": age_band(row[2]),
         "topic": row[3], "sign": row[4], "raw_posts": row[5], "usable_posts": row[6]}
        for row in connection.execute(query)
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    policy = json.loads(args.config.read_text())
    filters = policy["text_filters"]
    author_minimum = int(policy["author_filters"]["min_eligible_documents"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    database = args.work_dir / "preprocessing.sqlite3"
    built = build_database(args.input_dir, database, args.output_dir / "original_posts.jsonl.gz")
    connection = built.pop("connection")
    decisions = classify(
        connection,
        int(filters["min_words"]),
        int(filters["max_words"]),
        float(filters["min_alpha_fraction"]),
        set(filters.get("confirmed_near_duplicate_post_ids", [])),
    )
    content_filter_counts = apply_language_and_quotation_filters(
        connection,
        args.input_dir,
        filters["language_filter"],
        filters["quotation_filter"],
    )
    decisions = Counter(dict(connection.execute("SELECT decision, COUNT(*) FROM posts GROUP BY decision").fetchall()))
    authors = author_table(connection)
    eligibility = {str(threshold): sum(int(row["usable_posts"]) >= threshold for row in authors) for threshold in (5, 10, 20)}
    eligible = [row for row in authors if int(row["usable_posts"]) >= author_minimum]
    assignment = allocate_splits(eligible, policy["author_split"], int(policy["seed"]))

    with (args.output_dir / "authors.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["author_id", "gender", "age", "age_band", "topic", "sign", "raw_posts", "usable_posts", "eligible", "split"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in authors:
            writer.writerow({**row, "eligible": int(str(row["author_id"]) in assignment), "split": assignment.get(str(row["author_id"]), "excluded")})

    post_rows = {row[0]: row[1:] for row in connection.execute(
        "SELECT post_id, decision, rejection_reasons, text_hash, word_count, alpha_fraction, "
        "non_english_fraction, ambiguous_language_fraction, quoted_character_fraction FROM posts"
    )}
    outputs = {split: open_jsonl(args.output_dir / f"{split}.jsonl.gz") for split in ("train", "validation", "test")}
    rejected_stream = open_jsonl(args.output_dir / "rejected_posts.jsonl.gz")
    samples: dict[str, list[dict[str, object]]] = defaultdict(list)
    split_posts = Counter()
    split_hashes: dict[str, set[str]] = defaultdict(set)
    try:
        for record in iter_posts(args.input_dir):
            original = str(record.pop("original_text"))
            decision, reasons, text_hash, words, alpha, foreign, ambiguous, quoted = post_rows[str(record["post_id"])]
            author = str(record["author_id"])
            split = assignment.get(author)
            cleaned = clean_text(original)
            if decision == "usable" and split:
                output = {
                    "author_id": author, "post_id": record["post_id"], "text": cleaned,
                    "split": split, "date": record["date"], "source_file": record["source_file"],
                    "source_index": record["source_index"], "text_sha256": text_hash,
                    "word_count": words, "policy_version": policy["schema_version"],
                    "non_english_fraction": foreign,
                    "ambiguous_language_fraction": ambiguous,
                    "quoted_character_fraction": quoted,
                }
                outputs[split].write(json.dumps(output, ensure_ascii=False) + "\n")
                split_posts[split] += 1
                split_hashes[split].add(text_hash)
                if len(samples["retained"]) < 100:
                    samples["retained"].append({**output, "text": cleaned[:500]})
            elif decision != "usable":
                rejected_stream.write(json.dumps({
                    "author_id": author, "post_id": record["post_id"], "decision": decision,
                    "reasons": reasons.split(";") if reasons else [], "text_sha256": text_hash,
                    "word_count": words, "alpha_fraction": alpha,
                    "non_english_fraction": foreign,
                    "ambiguous_language_fraction": ambiguous,
                    "quoted_character_fraction": quoted,
                }, ensure_ascii=False) + "\n")
                key = str(reasons.split(";")[0] if decision in {"rejected_quality", "rejected_content"} else decision)
                if len(samples[key]) < 30:
                    samples[key].append({"author_id": author, "post_id": record["post_id"], "reason": key, "text": cleaned[:500]})
    finally:
        for stream in outputs.values():
            stream.close()
        rejected_stream.close()

    author_splits = Counter(assignment.values())
    exact_intersections = {
        "train_validation": len(split_hashes["train"] & split_hashes["validation"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "validation_test": len(split_hashes["validation"] & split_hashes["test"]),
    }
    summary = {
        "schema_version": policy["schema_version"], "seed": policy["seed"],
        "source_xml_files": len(list(args.input_dir.glob("*.xml"))), "source_posts": built["posts"],
        "source_quality_observations": built, "decisions": dict(decisions),
        "content_filter_counts": dict(content_filter_counts),
        "authors_total": len(authors), "eligibility_by_minimum_usable_posts": eligibility,
        "selected_minimum_usable_posts": author_minimum,
        "split_authors": dict(author_splits), "split_posts": dict(split_posts),
        "exact_text_hash_intersections": exact_intersections,
        "retained_posts": sum(split_posts.values()),
        "usable_posts_excluded_with_ineligible_authors": decisions["usable"] - sum(split_posts.values()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "inspection_samples.json").open("w", encoding="utf-8") as stream:
        json.dump(samples, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    connection.close()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
