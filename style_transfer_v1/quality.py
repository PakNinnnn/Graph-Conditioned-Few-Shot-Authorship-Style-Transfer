"""Configurable rule-based quality filters for (original, rewrite) pairs.

Used for Stage I neutralized pairs and as extra hallucination checks on
Stage II candidates.  Every check returns a named rejection reason so audits
can report exactly why a pair was dropped.  These filters are our additions;
TinyStyler's published Stage I pipeline applies only the 60-token length skip.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

NEGATIONS = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "nowhere", "without", "cannot", "n't", "dont", "didnt", "doesnt", "isnt", "wasnt", "cant", "wont", "aren't", "weren't"}
QUALIFIERS = {"maybe", "might", "perhaps", "probably", "possibly", "almost", "nearly", "only", "about", "approximately", "roughly", "sometimes", "usually", "rarely", "seldom", "some", "most", "few"}
# Epistemic hedges: dropping or adding one changes how certain a claim is
# ("perhaps I could go" vs "I'll go"), which MIS tends to tolerate.
HEDGES = {"maybe", "might", "perhaps", "probably", "possibly", "likely", "unlikely", "seem", "seems", "seemed", "apparently", "presumably", "supposedly"}
NAMED_ENTITY_LABELS = ("PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "PRODUCT", "WORK_OF_ART", "LAW", "LANGUAGE")
_NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")
_WORD = re.compile(r"[A-Za-z']+|n't")
_URL = re.compile(r"(?:https?|ftp)://\S+|www\.\S+", re.IGNORECASE)


@dataclass
class QualityConfig:
    min_words: int = 4
    min_length_ratio: float = 0.5        # rewrite words / original words
    max_length_ratio: float = 1.8
    reject_identity: bool = True
    max_copy_ratio: float | None = 0.95  # char-level similarity; None disables
    require_numbers: bool = True
    require_negation_parity: bool = True
    require_qualifier_parity: bool = False
    min_entity_recall: float | None = 0.5  # spaCy NER over entity_labels, None disables
    min_named_entity_recall: float | None = None  # stricter check over NAMED_ENTITY_LABELS only
    require_hedge_parity: bool = False
    reject_truncated: bool = True
    reject_new_urls: bool = True
    max_repeated_trigram: int = 2
    min_semantic_score: float | None = None  # filled from a model score if given
    entity_labels: tuple[str, ...] = field(default=("PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "EVENT", "PRODUCT", "WORK_OF_ART", "DATE", "MONEY", "QUANTITY", "CARDINAL", "PERCENT", "TIME"))


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def words(text: str) -> list[str]:
    return [token.lower() for token in _WORD.findall(text.replace("’", "'"))]


def numbers(text: str) -> set[str]:
    return {value.replace(",", "") for value in _NUMBER.findall(text)}


def has_negation(text: str) -> bool:
    tokens = words(text)
    return any(token in NEGATIONS or token.endswith("n't") for token in tokens)


def qualifiers(text: str) -> set[str]:
    return {token for token in words(text) if token in QUALIFIERS}


def copy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b), autojunk=False).ratio()


def max_trigram_repeats(text: str) -> int:
    tokens = words(text)
    counts: dict[tuple, int] = {}
    for index in range(len(tokens) - 2):
        key = tuple(tokens[index:index + 3])
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values(), default=0)


def _token_kept(token: str, rewrite_tokens: set[str]) -> bool:
    """Exact match, or a near-identical spelling (PEGASUS often fixes typos: "Austrailian")."""
    if token in rewrite_tokens:
        return True
    if len(token) < 5:
        return False
    return any(other[:1] == token[:1] and abs(len(other) - len(token)) <= 2 and SequenceMatcher(None, token, other).ratio() >= 0.85 for other in rewrite_tokens)


def entity_recall(original: str, rewrite: str, nlp, labels, doc=None, require_titlecase: bool = False) -> float | None:
    """Fraction of source entities whose content tokens all survive in ``rewrite``.

    Token-level (not substring) matching: spaCy spans often carry function
    words or symbols ("no more $10" -> "10"), so an entity counts as kept when
    every non-stopword alphanumeric token of it appears in the rewrite (allowing
    near-identical spellings).  ``require_titlecase`` ignores entities with no
    Titlecase token: on blog text spaCy tags slang as names ("kinda", "WTF",
    "LoL"), and removing slang is exactly what neutralization should do.
    ``doc`` lets callers reuse one parse of ``original`` for several checks.
    """
    entities = set()
    for ent in (doc if doc is not None else nlp(original)).ents:
        if ent.label_ not in labels:
            continue
        if require_titlecase and not any(t.is_title and len(t.text) > 1 for t in ent):
            continue
        tokens = frozenset(t.lower_ for t in ent if (t.is_alpha or t.like_num) and not t.is_stop)
        if tokens:
            entities.add(tokens)
    if not entities:
        return None
    rewrite_tokens = set(re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", rewrite.lower()))
    return sum(1 for entity in entities if all(_token_kept(t, rewrite_tokens) for t in entity)) / len(entities)


def longest_common_ngram(a: str, b: str) -> int:
    """Length (tokens) of the longest shared contiguous token span."""
    x, y = words(a), words(b)
    if not x or not y:
        return 0
    best, previous = 0, [0] * (len(y) + 1)
    for i in range(1, len(x) + 1):
        current = [0] * (len(y) + 1)
        for j in range(1, len(y) + 1):
            if x[i - 1] == y[j - 1]:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def check_pair(original: str, rewrite: str, config: QualityConfig, *, nlp=None, hit_max_length: bool = False, semantic_score: float | None = None) -> tuple[list[str], dict]:
    """Return (rejection reasons, diagnostic scores)."""
    reasons, scores = [], {}
    if not rewrite or not rewrite.strip():
        return ["empty"], scores
    original_words, rewrite_words = words(original), words(rewrite)
    ratio = len(rewrite_words) / max(len(original_words), 1)
    scores.update(length_ratio=ratio, copy_ratio=copy_ratio(original, rewrite), max_trigram_repeats=max_trigram_repeats(rewrite))
    if len(rewrite_words) < config.min_words:
        reasons.append("too_short")
    if ratio < config.min_length_ratio:
        reasons.append("severely_shortened")
    if ratio > config.max_length_ratio:
        reasons.append("severely_lengthened")
    if config.reject_identity and normalize(original) == normalize(rewrite):
        reasons.append("identity")
    elif config.max_copy_ratio is not None and scores["copy_ratio"] > config.max_copy_ratio:
        reasons.append("near_copy")
    if config.reject_truncated and hit_max_length:
        reasons.append("truncated_at_max_length")
    if config.require_numbers and not numbers(original) <= numbers(rewrite):
        reasons.append("number_mismatch")
    if config.require_numbers and numbers(rewrite) - numbers(original):
        reasons.append("hallucinated_number")
    if config.require_negation_parity and has_negation(original) != has_negation(rewrite):
        reasons.append("negation_mismatch")
    if config.require_qualifier_parity and bool(qualifiers(original)) != bool(qualifiers(rewrite)):
        reasons.append("qualifier_mismatch")
    if config.require_hedge_parity and bool(set(words(original)) & HEDGES) != bool(set(words(rewrite)) & HEDGES):
        reasons.append("hedge_mismatch")
    if config.reject_new_urls:
        source_urls = set(_URL.findall(original))
        if any(url not in source_urls for url in _URL.findall(rewrite)):
            reasons.append("hallucinated_url")
    if scores["max_trigram_repeats"] > config.max_repeated_trigram:
        reasons.append("degenerate_repetition")
    if nlp is not None and (config.min_entity_recall is not None or config.min_named_entity_recall is not None):
        doc = nlp(original)
        if config.min_entity_recall is not None:
            recall = entity_recall(original, rewrite, nlp, config.entity_labels, doc=doc)
            scores["entity_recall"] = recall
            if recall is not None and recall < config.min_entity_recall:
                reasons.append("entity_loss")
        if config.min_named_entity_recall is not None:
            recall = entity_recall(original, rewrite, nlp, NAMED_ENTITY_LABELS, doc=doc, require_titlecase=True)
            scores["named_entity_recall"] = recall
            if recall is not None and recall < config.min_named_entity_recall:
                reasons.append("named_entity_loss")
    if semantic_score is not None:
        scores["semantic_score"] = semantic_score
        if config.min_semantic_score is not None and semantic_score < config.min_semantic_score:
            reasons.append("semantic_drift")
    return reasons, scores
