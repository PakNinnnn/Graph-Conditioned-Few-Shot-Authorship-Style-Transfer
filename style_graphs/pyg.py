"""Conversion from NetworkX style graphs to PyTorch Geometric Data."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import torch
from torch_geometric.data import Data

NODE_FEATURE_NAMES = (
    "weight", "log1p_count", "position", "log1p_token_count",
    "is_pos", "is_function_word", "is_punctuation", "is_sentence",
)
EDGE_FEATURE_NAMES = ("weight", "log1p_count", "mean_distance")
UNKNOWN_TOKEN = "<UNK>"


@dataclass(frozen=True)
class GraphVocabulary:
    node_labels: tuple[str, ...]
    edge_types: tuple[str, ...]

    @classmethod
    def from_graphs(cls, graphs, *, include_unknown: bool = True) -> "GraphVocabulary":
        if isinstance(graphs, dict):
            graphs = graphs.values()
        node_labels = sorted({str(data.get("vocab_label", node)) for graph in graphs for node, data in graph.nodes(data=True)})
        edge_types = sorted({str(data.get("relation", "unknown")) for graph in graphs for *_, data in (graph.edges(data=True, keys=True) if graph.is_multigraph() else graph.edges(data=True))})
        if include_unknown:
            node_labels = [UNKNOWN_TOKEN, *node_labels]
            edge_types = [UNKNOWN_TOKEN, *edge_types]
        return cls(tuple(node_labels), tuple(edge_types))


def graph_to_pyg(graph: nx.Graph, vocabulary: GraphVocabulary | None = None) -> Data:
    vocabulary = vocabulary or GraphVocabulary.from_graphs([graph])
    node_to_index = {node: index for index, node in enumerate(graph.nodes())}
    label_to_index = {label: index for index, label in enumerate(vocabulary.node_labels)}
    edge_to_index = {label: index for index, label in enumerate(vocabulary.edge_types)}
    node_features, node_ids = [], []
    for node, data in graph.nodes(data=True):
        kind = data.get("node_kind", "")
        node_features.append([
            float(data.get("weight", 0)), math.log1p(float(data.get("count", 0))),
            float(data.get("position", 0)), math.log1p(float(data.get("token_count", 0))),
            float(kind == "pos"), float(kind == "function_word"),
            float(kind == "punctuation"), float(kind == "sentence"),
        ])
        label = str(data.get("vocab_label", node))
        node_ids.append(label_to_index.get(label, label_to_index.get(UNKNOWN_TOKEN, 0)))

    indices, edge_attributes, edge_types = [], [], []
    edges = graph.edges(data=True, keys=True) if graph.is_multigraph() else graph.edges(data=True)
    for edge in edges:
        left, right, data = edge[0], edge[1], edge[-1]
        directions = [(left, right)] if graph.is_directed() or left == right else [(left, right), (right, left)]
        for source, target in directions:
            indices.append([node_to_index[source], node_to_index[target]])
            edge_attributes.append([
                float(data.get("weight", 0)), math.log1p(float(data.get("count", 0))),
                float(data.get("mean_distance", 0)),
            ])
            relation = str(data.get("relation", "unknown"))
            edge_types.append(edge_to_index.get(relation, edge_to_index.get(UNKNOWN_TOKEN, 0)))
    edge_index = torch.tensor(indices, dtype=torch.long).t().contiguous() if indices else torch.empty((2, 0), dtype=torch.long)
    return Data(
        x=torch.tensor(node_features, dtype=torch.float32) if node_features else torch.empty((0, len(NODE_FEATURE_NAMES))),
        node_id=torch.tensor(node_ids, dtype=torch.long), edge_index=edge_index,
        edge_attr=torch.tensor(edge_attributes, dtype=torch.float32) if edge_attributes else torch.empty((0, len(EDGE_FEATURE_NAMES))),
        edge_type=torch.tensor(edge_types, dtype=torch.long), graph_type=graph.graph.get("graph_type"),
        node_feature_names=NODE_FEATURE_NAMES, edge_feature_names=EDGE_FEATURE_NAMES,
    )
