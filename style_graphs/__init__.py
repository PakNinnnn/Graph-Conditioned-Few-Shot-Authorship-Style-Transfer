"""Linguistic style graph extraction."""

from .aggregate import build_author_graphs
from .extractors import (
    ExtractionConfig,
    build_all_graphs,
    build_discourse_graph,
    build_lexical_graph,
    build_syntactic_graph,
    load_nlp,
)
from .features import export_frequency_features
from .pyg import GraphVocabulary, graph_to_pyg
from .serialization import graph_from_dict, graph_to_dict, load_graphs, save_graphs

__all__ = [
    "ExtractionConfig", "GraphVocabulary", "build_all_graphs",
    "build_author_graphs", "build_discourse_graph", "build_lexical_graph",
    "build_syntactic_graph", "export_frequency_features", "graph_from_dict",
    "graph_to_dict", "graph_to_pyg", "load_graphs", "load_nlp", "save_graphs",
]
