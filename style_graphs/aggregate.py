"""Author-level aggregation across a variable number of documents."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import networkx as nx
from spacy.language import Language

from .extractors import ExtractionConfig, _normalize_graph, build_all_graphs, load_nlp

SPACE_RE = re.compile(r"\s+")


def _document_key(text: str) -> str:
    normalized = SPACE_RE.sub(" ", text).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


def _merge_count_graph(target: nx.Graph, source: nx.Graph) -> None:
    for node, data in source.nodes(data=True):
        if node not in target:
            target.add_node(node, **{key: value for key, value in data.items() if key != "weight"})
        else:
            target.nodes[node]["count"] = target.nodes[node].get("count", 0) + data.get("count", 0)
    edges = source.edges(data=True, keys=True) if source.is_multigraph() else source.edges(data=True)
    for edge in edges:
        if source.is_multigraph():
            left, right, key, data = edge
            if target.has_edge(left, right, key):
                current = target[left][right][key]
                current["count"] = current.get("count", 0) + data.get("count", 0)
            else:
                target.add_edge(left, right, key=key, **{k: v for k, v in data.items() if k != "weight"})
        else:
            left, right, data = edge
            if target.has_edge(left, right):
                current = target[left][right]
                current["count"] = current.get("count", 0) + data.get("count", 0)
                current["distance_sum"] = current.get("distance_sum", 0) + data.get("distance_sum", 0)
                current["distance_count"] = current.get("distance_count", 0) + data.get("distance_count", 0)
            else:
                target.add_edge(left, right, **{k: v for k, v in data.items() if k not in {"weight", "mean_distance"}})


def build_author_graphs(
    documents: list[str],
    *,
    nlp: Language | None = None,
    config: ExtractionConfig | None = None,
    deduplicate_documents: bool = True,
    cache=None,
) -> dict[str, nx.Graph]:
    """Aggregate K documents, summing counts before global normalization."""
    config = config or ExtractionConfig()
    nlp = nlp or load_nlp(config.model_name)
    unique_documents = []
    seen = set()
    for text in documents:
        key = _document_key(text or "")
        if deduplicate_documents and key in seen:
            continue
        seen.add(key)
        unique_documents.append(text or "")

    syntax = nx.MultiDiGraph(graph={"graph_type": "syntactic", "schema_version": 1, "config": config.to_dict()})
    lexical = nx.Graph(graph={"graph_type": "lexical", "schema_version": 1, "config": config.to_dict()})
    discourse = nx.DiGraph(graph={"graph_type": "discourse", "schema_version": 1, "config": config.to_dict(), "shallow_discourse": True})

    for document_index, text in enumerate(unique_documents):
        graphs = cache.get_or_build(text, nlp=nlp, config=config) if cache else build_all_graphs(text, nlp=nlp, config=config)
        _merge_count_graph(syntax, graphs["syntactic"])
        _merge_count_graph(lexical, graphs["lexical"])
        mapping = {node: f"document:{document_index}:{node}" for node in graphs["discourse"]}
        relabeled = nx.relabel_nodes(graphs["discourse"], mapping, copy=True)
        discourse.update(relabeled)

    for graph, graph_type in (
        (syntax, "syntactic"), (lexical, "lexical"), (discourse, "discourse")
    ):
        graph.graph.update(
            graph_type=graph_type, schema_version=1, config=config.to_dict()
        )
        graph.graph.update(document_count=len(unique_documents), requested_document_count=len(documents))
        _normalize_graph(graph)
    return {"syntactic": syntax, "discourse": discourse, "lexical": lexical}
