"""Frozen-split loading, coherent segmentation and author-balanced episodes.

Published-procedure notes (TinyStyler, Horvitz et al. 2024):
  * TinyStyler reconstructs short Reddit comments (<= 60 PEGASUS tokens; longer
    texts are skipped) conditioned on a style embedding of the *target text
    itself*.
  * Our modification: the style vector comes from K *other* posts of the same
    author (``support_post_ids``), never from the reconstructed target.  Long
    blog posts are split into coherent groups of consecutive whole sentences
    that fit the neutralizer's 60-token window instead of being truncated.
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .common import progress, sha256_text, stable_seed

SPLITS = ("train", "validation", "test")


# --------------------------------------------------------------------------- #
# Frozen split access
# --------------------------------------------------------------------------- #
def eligible_authors(data_dir: str | Path, split: str, minimum_posts: int = 10) -> list[str]:
    """Authors of one frozen split, as recorded in ``authors.csv``."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split}")
    output = []
    with (Path(data_dir) / "authors.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == split and row["eligible"] == "1" and int(row["usable_posts"]) >= minimum_posts:
                output.append(row["author_id"])
    return sorted(output)


def load_posts(
    data_dir: str | Path, split: str, authors: Iterable[str] | None = None,
) -> dict[str, list[dict]]:
    """Return ``author -> posts`` (sorted by post id) for one frozen split."""
    selected = set(authors) if authors is not None else None
    output: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(Path(data_dir) / f"{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in progress(stream, desc=f"load {split} posts", unit="post"):
            row = json.loads(line)
            if row["split"] != split:
                raise RuntimeError(f"split leakage: {row['post_id']} in {split} file")
            if selected is None or row["author_id"] in selected:
                output[row["author_id"]].append({
                    "post_id": row["post_id"], "text": row["text"],
                    # Our own hash of the exact text (keys the embedding cache).
                    "text_sha256": sha256_text(row["text"]),
                })
    for posts in output.values():
        posts.sort(key=lambda post: post["post_id"])
    return dict(output)


class PostStore:
    """``post_id -> text`` lookup over one or more loaded splits."""

    def __init__(self, posts_by_author: dict[str, list[dict]]):
        self.text = {post["post_id"]: post["text"] for posts in posts_by_author.values() for post in posts}

    def __getitem__(self, post_id: str) -> str:
        return self.text[post_id]

    def texts(self, post_ids: Sequence[str]) -> list[str]:
        return [self.text[post_id] for post_id in post_ids]


# --------------------------------------------------------------------------- #
# Coherent segmentation
# --------------------------------------------------------------------------- #
_SENTENCE_END = re.compile(r"[.!?…]['\")\]]*$")


def word_length(text: str) -> int:
    return len(text.split())


class SentenceSegmenter:
    """Pack consecutive whole sentences into segments under a token budget.

    Segments never cut a sentence.  A sentence longer than the budget is
    dropped (TinyStyler likewise skips over-long inputs instead of truncating).
    """

    def __init__(
        self, token_length: Callable[[str], int] = word_length, *, max_tokens: int = 60,
        min_words: int = 8, max_sentences: int = 4, nlp=None,
    ):
        self.token_length = token_length
        self.max_tokens = max_tokens
        self.min_words = min_words
        self.max_sentences = max_sentences
        if nlp is None:
            import spacy
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
        self.nlp = nlp

    def sentences(self, text: str) -> list[str]:
        doc = self.nlp(" ".join(text.split()))
        return [span.text.strip() for span in doc.sents if span.text.strip()]

    def segments(self, text: str) -> list[str]:
        output, current = [], []

        def flush():
            if current:
                segment = " ".join(current)
                if word_length(segment) >= self.min_words:
                    output.append(segment)
                current.clear()

        for sentence in self.sentences(text):
            if self.token_length(sentence) > self.max_tokens:
                flush()
                continue
            candidate = " ".join([*current, sentence])
            if current and (self.token_length(candidate) > self.max_tokens or len(current) >= self.max_sentences):
                flush()
            current.append(sentence)
        flush()
        return output


def ends_cleanly(text: str) -> bool:
    return bool(_SENTENCE_END.search(text.strip()))


# --------------------------------------------------------------------------- #
# Stage I reconstruction episodes
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeConfig:
    k_values: tuple[int, ...] = (1, 3, 5)
    episodes_per_author: int = 1
    max_authors: int | None = None
    seed: int = 20261104
    # Remove the corpus hyperlink placeholder ("urlLink") from *target* segments only.
    # Support posts stay raw: the GCN style encoder was trained on raw text.
    strip_link_markers: bool = False


_LINK_MARKER = re.compile(r"\burlLink\b", re.IGNORECASE)


def strip_link_markers(text: str) -> str:
    """Drop the Blog-corpus link placeholder and tidy the spacing it leaves."""
    text = _LINK_MARKER.sub(" ", text)
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    return " ".join(text.split())


def _choose_authors(authors: list[str], limit: int | None, seed: int, tag: str) -> list[str]:
    authors = sorted(authors)
    if limit is None or limit >= len(authors):
        return authors
    rng = random.Random(stable_seed(seed, tag, "authors"))
    return sorted(rng.sample(authors, limit))


def build_reconstruction_episodes(
    posts_by_author: dict[str, list[dict]], split: str, segmenter: SentenceSegmenter,
    config: EpisodeConfig,
) -> tuple[list[dict], dict]:
    """Each author contributes the same number of episodes (balanced sampling).

    The target segment always comes from a post that is not in the support set,
    and supports with an identical text hash to the target post are excluded.
    """
    authors = _choose_authors(list(posts_by_author), config.max_authors, config.seed, split)
    episodes, skipped = [], defaultdict(int)
    max_k = max(config.k_values)
    for author in progress(authors, desc=f"{split} episodes", unit="author"):
        rng = random.Random(stable_seed(config.seed, "episode", split, author))
        posts = list(posts_by_author[author])
        rng.shuffle(posts)
        clean = strip_link_markers if config.strip_link_markers else (lambda text: text)
        segment_cache = {post["post_id"]: segmenter.segments(clean(post["text"])) for post in posts}
        target_candidates = [post for post in posts if segment_cache[post["post_id"]]]
        if not target_candidates:
            skipped["no_valid_segment"] += 1
            continue
        for index in range(config.episodes_per_author):
            target = target_candidates[index % len(target_candidates)]
            pool = [post for post in posts if post["post_id"] != target["post_id"] and post["text_sha256"] != target["text_sha256"]]
            k = config.k_values[rng.randrange(len(config.k_values))]
            if len(pool) < max_k:
                skipped["insufficient_support_posts"] += 1
                continue
            supports = rng.sample(pool, k)
            segments = segment_cache[target["post_id"]]
            segment_index = rng.randrange(len(segments))
            episodes.append({
                "episode_id": f"{split}:{author}:e{index}", "split": split,
                "author_id": author, "k": k,
                "support_post_ids": [post["post_id"] for post in supports],
                "support_text_sha256": [post["text_sha256"] for post in supports],
                "target_post_id": target["post_id"], "segment_index": segment_index,
                "segment_count": len(segments), "target_text": segments[segment_index],
                "episode_seed": config.seed,
            })
    summary = {
        "split": split, "authors_requested": len(authors), "episodes": len(episodes),
        "authors_with_episodes": len({row["author_id"] for row in episodes}),
        "skipped": dict(skipped), "k_counts": _counts(row["k"] for row in episodes),
    }
    return episodes, summary


def _counts(values) -> dict[str, int]:
    output: dict[str, int] = defaultdict(int)
    for value in values:
        output[str(value)] += 1
    return dict(sorted(output.items()))


# --------------------------------------------------------------------------- #
# Stage II synthetic transfer tasks (train authors only)
# --------------------------------------------------------------------------- #
def build_transfer_tasks(
    posts_by_author: dict[str, list[dict]], split: str, segmenter: SentenceSegmenter, *,
    task_count: int, k_values: Sequence[int], seed: int, style_pool_size: int = 16,
) -> tuple[list[dict], dict]:
    """Pair disjoint source/target authors as in TinyStyler's pairing script.

    Authors are split once into source and target halves; extra rounds re-pair
    with a cyclic shift so every author is used a balanced number of times.
    """
    rng = random.Random(stable_seed(seed, "transfer", split))
    authors = sorted(posts_by_author)
    rng.shuffle(authors)
    half = len(authors) // 2
    sources, targets = sorted(authors[:half]), sorted(authors[half:2 * half])
    rng.shuffle(sources)
    rng.shuffle(targets)
    segments = {}

    def author_segments(author):
        if author not in segments:
            segments[author] = [
                (post["post_id"], index, text)
                for post in posts_by_author[author]
                for index, text in enumerate(segmenter.segments(post["text"]))
            ]
        return segments[author]

    tasks, round_index = [], 0
    max_k = max(k_values)
    bar = progress(total=task_count, desc="stage2 tasks", unit="task")
    while len(tasks) < task_count and round_index < 1000:
        for position, source in enumerate(sources):
            if len(tasks) >= task_count:
                break
            target = targets[(position + round_index) % len(targets)]
            local = random.Random(stable_seed(seed, "task", source, target, round_index))
            source_segments = author_segments(source)
            if not source_segments or len(posts_by_author[target]) < max_k + 1:
                continue
            post_id, segment_index, source_text = local.choice(source_segments)
            target_posts = list(posts_by_author[target])
            local.shuffle(target_posts)
            k = k_values[local.randrange(len(k_values))]
            references = target_posts[:k]
            target_pool = [item for item in author_segments(target)][:style_pool_size]
            source_pool = [item for item in source_segments if item[0] != post_id][: style_pool_size - 1]
            tasks.append({
                "task_id": f"{split}:{source}->{target}:r{round_index}", "split": split,
                "source_author": source, "target_author": target, "k": k,
                "source_post_id": post_id, "source_segment_index": segment_index,
                "source_text": source_text,
                "support_post_ids": [post["post_id"] for post in references],
                "support_text_sha256": [post["text_sha256"] for post in references],
                "source_style_texts": [source_text, *[text for *_, text in source_pool]],
                "target_style_texts": [text for *_, text in target_pool],
                "task_seed": seed,
            })
            bar.update(1)
        round_index += 1
    bar.close()
    return tasks, {"tasks": len(tasks), "rounds": round_index, "source_authors": len(sources), "target_authors": len(targets), "k_counts": _counts(row["k"] for row in tasks)}


# --------------------------------------------------------------------------- #
# Track B benchmark manifest (STYLL-shaped, on frozen dev/test authors)
# --------------------------------------------------------------------------- #
def build_transfer_benchmark(
    posts_by_author: dict[str, list[dict]], split: str, segmenter: SentenceSegmenter, *,
    source_authors: int = 15, target_authors: int = 15, texts_per_author: int = 16,
    reference_posts: int = 5, k_values: Sequence[int] = (1, 3, 5), seed: int = 20261104,
) -> dict:
    """Mirror STYLL/HyperStyler: 15 source x 15 target authors, 16 texts each.

    Target authors provide nested reference posts (K=1 is a prefix of K=3, ...)
    for the conditioning encoder and *separate* evaluation texts from their other
    posts for the TOWARDS metric, so the evaluator never sees conditioning posts.
    """
    if max(k_values) > reference_posts:
        raise ValueError("reference_posts must cover max K")
    rng = random.Random(stable_seed(seed, "benchmark", split))
    candidates = sorted(posts_by_author)
    rng.shuffle(candidates)
    sources, targets = {}, {}
    for author in candidates:
        if len(sources) >= source_authors and len(targets) >= target_authors:
            break
        posts = list(posts_by_author[author])
        local = random.Random(stable_seed(seed, "benchmark_author", author))
        local.shuffle(posts)
        if len(targets) < target_authors:
            references, rest = posts[:reference_posts], posts[reference_posts:]
            texts = [(post["post_id"], i, text) for post in rest for i, text in enumerate(segmenter.segments(post["text"]))]
            if len(texts) >= texts_per_author:
                chosen = local.sample(texts, texts_per_author)
                targets[author] = {
                    "reference_post_ids": [post["post_id"] for post in references],
                    "reference_texts": [post["text"] for post in references],
                    "evaluation_texts": [text for *_, text in chosen],
                    "evaluation_ids": [f"{post_id}#{i}" for post_id, i, _ in chosen],
                }
                continue
        if len(sources) < source_authors:
            texts = [(post["post_id"], i, text) for post in posts for i, text in enumerate(segmenter.segments(post["text"]))]
            if len(texts) >= texts_per_author:
                chosen = local.sample(texts, texts_per_author)
                sources[author] = {
                    "texts": [text for *_, text in chosen],
                    "text_ids": [f"{post_id}#{i}" for post_id, i, _ in chosen],
                }
    if len(sources) < source_authors or len(targets) < target_authors:
        raise RuntimeError("not enough eligible authors for the benchmark")
    return {
        "schema_version": 1, "track": "B", "split": split, "seed": seed,
        "k_values": list(k_values), "texts_per_author": texts_per_author,
        "source_authors": sources, "target_authors": targets,
    }


def styll_to_manifest(path: str | Path, shard: str, reference_count: int | None = None) -> dict:
    """Convert a published STYLL split (TinyStyler repo) to the shared manifest.

    In STYLL the 16 target texts serve both as conditioning references and as
    the TOWARDS evaluation set; we keep that published convention for Track A.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    targets = {}
    for author, texts in data["target_authors"].items():
        references = texts if reference_count is None else texts[:reference_count]
        targets[author] = {
            "reference_post_ids": [f"{author}#{i}" for i in range(len(references))],
            "reference_texts": references, "evaluation_texts": texts,
            "evaluation_ids": [f"{author}#{i}" for i in range(len(texts))],
        }
    return {
        "schema_version": 1, "track": "A", "split": f"styll_{shard}", "seed": None,
        "k_values": [len(next(iter(targets.values()))["reference_texts"])],
        "texts_per_author": 16,
        "source_authors": {author: {"texts": texts, "text_ids": [f"{author}#{i}" for i in range(len(texts))]} for author, texts in data["source_authors"].items()},
        "target_authors": targets, "source_file_sha256": sha256_text(Path(path).read_text(encoding="utf-8")),
    }


def expand_benchmark_tasks(manifest: dict, k_values: Sequence[int] | None = None) -> list[dict]:
    """Every (source author, target author, K, source text) transformation."""
    tasks = []
    for k in k_values or manifest["k_values"]:
        for source, source_data in sorted(manifest["source_authors"].items()):
            for target, target_data in sorted(manifest["target_authors"].items()):
                if source == target:
                    continue
                for index, text in enumerate(source_data["texts"]):
                    tasks.append({
                        "task_id": f"{manifest['split']}:k{k}:{source}->{target}:{index}",
                        "k": int(k), "source_author": source, "target_author": target,
                        "source_index": index, "source_text": text,
                        "reference_texts": target_data["reference_texts"][:k],
                        "reference_ids": target_data["reference_post_ids"][:k],
                    })
    return tasks
