"""Deterministic document-level linguistic graph extractors."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Iterable

import networkx as nx
import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span

MODEL_NAME = "en_core_web_sm"
MODEL_VERSION = "3.8.0"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ExtractionConfig:
    lexical_window: int = 3
    lexical_within_sentence: bool = True
    model_name: str = MODEL_NAME
    model_version: str = MODEL_VERSION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# Closed grammatical vocabulary: no nouns, verbs, adjectives, or other topical
# lexical identities. Contractions are tokenized by spaCy, so their components
# (e.g. n't) are included where relevant.
FUNCTION_WORDS = frozenset("""
a about above after against all although am an and any are aren't around as at
be because been before being below between both but by can can't cannot could
couldn't did didn't do does doesn't doing don't down during each either enough
even every few for from further had hadn't has hasn't have haven't having he
he'd he'll he's her here here's hers herself him himself his how how's however
i i'd i'll i'm i've if in into is isn't it it's its itself just may me might
more most must mustn't my myself neither no nor not now of off on once only or
other ought our ours ourselves out over own same shall shan't she she'd she'll
she's should shouldn't since so some such than that that's the their theirs
them themselves then there there's therefore these they they'd they'll they're
they've this those though through to too under until up very was wasn't we we'd
we'll we're we've were weren't what what's when when's where where's whether
which while who who's whom why why's will with won't would wouldn't yet you
you'd you'll you're you've your yours yourself yourselves n't 'd 'll 'm 're 's
've
""".split())

PUNCTUATION_VOCAB = frozenset({
    ".", ",", "!", "?", ";", ":", "—", "–", "-", "…", "(", ")",
    "[", "]", "{", "}", '"', "'", "“", "”", "‘", "’", "/", "\\",
})

# First matching marker wins. Multiword markers precede their shorter forms.
DISCOURSE_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("concession", ("even though", "although", "though", "despite", "in spite of")),
    ("contrast", ("on the other hand", "in contrast", "however", "nevertheless", "nonetheless", "but", "yet")),
    ("cause", ("because", "since", "due to", "as a result of")),
    ("result", ("as a result", "therefore", "thus", "consequently", "hence", "so")),
    ("example", ("for example", "for instance", "specifically")),
    ("continuation", ("in addition", "furthermore", "moreover", "also", "and")),
    ("temporal", ("at first", "afterward", "afterwards", "meanwhile", "then", "next", "finally")),
)


@lru_cache(maxsize=2)
def load_nlp(model_name: str = MODEL_NAME) -> Language:
    return spacy.load(model_name)


def _metadata(graph: nx.Graph, graph_type: str, config: ExtractionConfig, **extra) -> None:
    graph.graph.update({
        "schema_version": SCHEMA_VERSION,
        "graph_type": graph_type,
        "model_name": config.model_name,
        "config": config.to_dict(),
        **extra,
    })


def _normalize_graph(graph: nx.Graph) -> nx.Graph:
    node_total = sum(float(data.get("count", 0)) for _, data in graph.nodes(data=True))
    edge_total = sum(float(data.get("count", 0)) for *_, data in graph.edges(data=True, keys=True)) if graph.is_multigraph() else sum(float(data.get("count", 0)) for *_, data in graph.edges(data=True))
    for _, data in graph.nodes(data=True):
        data["weight"] = float(data.get("count", 0)) / node_total if node_total else 0.0
    edge_iterator = graph.edges(data=True, keys=True) if graph.is_multigraph() else graph.edges(data=True)
    for edge in edge_iterator:
        data = edge[-1]
        data["weight"] = float(data.get("count", 0)) / edge_total if edge_total else 0.0
        if data.get("distance_count"):
            data["mean_distance"] = data["distance_sum"] / data["distance_count"]
    graph.graph["node_count_total"] = node_total
    graph.graph["edge_count_total"] = edge_total
    return graph


def _ensure_doc(text_or_doc: str | Doc, nlp: Language | None, config: ExtractionConfig) -> Doc:
    if isinstance(text_or_doc, Doc):
        return text_or_doc
    return (nlp or load_nlp(config.model_name))(text_or_doc or "")


def build_syntactic_graph(
    text: str | Doc,
    *,
    nlp: Language | None = None,
    config: ExtractionConfig | None = None,
) -> nx.MultiDiGraph:
    """Build a POS dependency graph with relation labels as parallel edge keys."""
    config = config or ExtractionConfig()
    graph = nx.MultiDiGraph()
    _metadata(graph, "syntactic", config)
    try:
        doc = _ensure_doc(text, nlp, config)
        graph.graph["parser_ok"] = bool(doc.has_annotation("DEP"))
        if not graph.graph["parser_ok"]:
            return graph
        node_counts = Counter(token.pos_ or "X" for token in doc if not token.is_space)
        edge_counts = Counter(
            (token.head.pos_ or "X", token.dep_ or "unknown", token.pos_ or "X")
            for token in doc if not token.is_space and token.head != token
        )
        for pos, count in sorted(node_counts.items()):
            graph.add_node(pos, node_kind="pos", vocab_label=f"POS:{pos}", count=count)
        for (parent, relation, child), count in sorted(edge_counts.items()):
            graph.add_edge(parent, child, key=relation, relation=relation, count=count)
        graph.graph.update(token_count=sum(node_counts.values()), dependency_count=sum(edge_counts.values()))
        return _normalize_graph(graph)
    except Exception as error:  # safe failure is part of the extractor contract
        graph.graph.update(parser_ok=False, error=f"{type(error).__name__}: {error}")
        return graph


def discourse_relation(sentence: Span) -> tuple[str, str | None]:
    """Assign a shallow relation from deterministic lexical marker rules."""
    lowered = " ".join(token.lower_ for token in sentence if not token.is_space)
    # Prefer sentence-initial markers; allow markers after opening punctuation.
    initial = lowered.lstrip('"\'“‘([{ ')
    for relation, markers in DISCOURSE_MARKERS:
        for marker in markers:
            if initial == marker or initial.startswith(marker + " ") or initial.startswith(marker + ","):
                return relation, marker
    return "unknown", None


def build_discourse_graph(
    text: str | Doc,
    *,
    nlp: Language | None = None,
    config: ExtractionConfig | None = None,
) -> nx.DiGraph:
    """Build a shallow sentence-sequence graph; this is not an RST parser."""
    config = config or ExtractionConfig()
    graph = nx.DiGraph()
    _metadata(graph, "discourse", config, shallow_discourse=True)
    try:
        doc = _ensure_doc(text, nlp, config)
        sentences = list(doc.sents) if doc.has_annotation("SENT_START") else []
        for index, sentence in enumerate(sentences):
            relation, marker = discourse_relation(sentence)
            token_count = sum(not token.is_space for token in sentence)
            graph.add_node(
                f"sentence:{index}", node_kind="sentence",
                vocab_label=f"DISCOURSE:{relation}", count=1,
                position=index / max(1, len(sentences) - 1), token_count=token_count,
                marker_relation=relation, marker=marker,
            )
        for index in range(len(sentences) - 1):
            target = graph.nodes[f"sentence:{index + 1}"]
            relation = target["marker_relation"]
            graph.add_edge(
                f"sentence:{index}", f"sentence:{index + 1}",
                relation=relation, marker=target["marker"], count=1,
            )
        graph.graph["sentence_count"] = len(sentences)
        return _normalize_graph(graph)
    except Exception as error:
        graph.graph["error"] = f"{type(error).__name__}: {error}"
        return graph


def _style_token(token) -> tuple[str, str] | None:
    lowered = token.lower_
    if token.is_punct:
        symbol = token.text if token.text in PUNCTUATION_VOCAB else "<PUNCT_OTHER>"
        return f"PUNCT:{symbol}", "punctuation"
    if lowered in FUNCTION_WORDS:
        return f"FUNC:{lowered}", "function_word"
    return None


def build_lexical_graph(
    text: str | Doc,
    *,
    nlp: Language | None = None,
    config: ExtractionConfig | None = None,
) -> nx.Graph:
    """Build function-word/punctuation co-occurrence using original positions."""
    config = config or ExtractionConfig()
    if config.lexical_window < 1:
        raise ValueError("lexical_window must be >= 1")
    graph = nx.Graph()
    _metadata(graph, "lexical", config)
    try:
        doc = _ensure_doc(text, nlp, config)
        node_counts: Counter[str] = Counter()
        node_kinds: dict[str, str] = {}
        edge_counts: Counter[tuple[str, str]] = Counter()
        distance_sums: Counter[tuple[str, str]] = Counter()
        spans: Iterable[Span] = doc.sents if config.lexical_within_sentence and doc.has_annotation("SENT_START") else (doc[:],)
        for sentence in spans:
            style_tokens: list[tuple[int, str]] = []
            for token in sentence:
                identified = _style_token(token)
                if identified:
                    node, kind = identified
                    node_counts[node] += 1
                    node_kinds[node] = kind
                    style_tokens.append((token.i, node))
            for left_index, (left_position, left_node) in enumerate(style_tokens):
                for right_position, right_node in style_tokens[left_index + 1:]:
                    distance = right_position - left_position
                    if distance > config.lexical_window:
                        break
                    pair = tuple(sorted((left_node, right_node)))
                    edge_counts[pair] += 1
                    distance_sums[pair] += distance
        for node, count in sorted(node_counts.items()):
            graph.add_node(node, node_kind=node_kinds[node], vocab_label=node, count=count)
        for pair, count in sorted(edge_counts.items()):
            graph.add_edge(
                *pair, relation="cooccurrence", count=count,
                distance_sum=distance_sums[pair], distance_count=count,
            )
        graph.graph.update(style_token_count=sum(node_counts.values()), cooccurrence_count=sum(edge_counts.values()))
        return _normalize_graph(graph)
    except Exception as error:
        graph.graph["error"] = f"{type(error).__name__}: {error}"
        return graph


def build_all_graphs(
    text: str,
    *,
    nlp: Language | None = None,
    config: ExtractionConfig | None = None,
) -> dict[str, nx.Graph]:
    config = config or ExtractionConfig()
    nlp = nlp or load_nlp(config.model_name)
    try:
        doc = nlp(text or "")
    except Exception:
        doc = nlp.make_doc(text or "")
    return {
        "syntactic": build_syntactic_graph(doc, nlp=nlp, config=config),
        "discourse": build_discourse_graph(doc, nlp=nlp, config=config),
        "lexical": build_lexical_graph(doc, nlp=nlp, config=config),
    }
