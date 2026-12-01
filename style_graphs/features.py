"""Sparse statistics equivalent to graph counts for non-graph baselines."""

from __future__ import annotations

import math
import statistics

import networkx as nx


def export_frequency_features(graphs: dict[str, nx.Graph]) -> dict[str, float]:
    features: dict[str, float] = {}
    syntax = graphs["syntactic"]
    for node, data in syntax.nodes(data=True):
        features[f"syntax.node.{node}"] = float(data.get("weight", 0))
    for parent, child, relation, data in syntax.edges(data=True, keys=True):
        features[f"syntax.edge.{parent}|{relation}|{child}"] = float(data.get("weight", 0))

    lexical = graphs["lexical"]
    for node, data in lexical.nodes(data=True):
        features[f"lexical.node.{node}"] = float(data.get("weight", 0))
    for left, right, data in lexical.edges(data=True):
        left, right = sorted((str(left), str(right)))
        features[f"lexical.edge.{left}|{right}"] = float(data.get("weight", 0))

    discourse = graphs["discourse"]
    relation_counts: dict[str, float] = {}
    for _, _, data in discourse.edges(data=True):
        relation = str(data.get("relation", "unknown"))
        relation_counts[relation] = relation_counts.get(relation, 0.0) + float(data.get("weight", 0))
    for relation, value in sorted(relation_counts.items()):
        features[f"discourse.relation.{relation}"] = value
    lengths = [float(data.get("token_count", 0)) for _, data in discourse.nodes(data=True)]
    features["discourse.sentence_length.mean"] = statistics.fmean(lengths) if lengths else 0.0
    features["discourse.sentence_length.std"] = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    features["discourse.sentences.log1p"] = math.log1p(len(lengths))
    return dict(sorted(features.items()))


def vectorize_sparse_features(
    feature_sets: list[dict[str, float]], vocabulary: list[str] | None = None,
) -> tuple[list[list[float]], list[str]]:
    vocabulary = vocabulary or sorted({key for features in feature_sets for key in features})
    return [[features.get(key, 0.0) for key in vocabulary] for features in feature_sets], vocabulary
