"""Small deterministic graph visualizations for inspection."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


def draw_graph(graph: nx.Graph, path: str | Path, *, title: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 7))
    if not graph:
        axis.text(.5, .5, "empty graph", ha="center", va="center")
        axis.axis("off")
    else:
        layout = nx.spring_layout(graph, seed=17, weight="weight")
        sizes = [300 + 3000 * float(graph.nodes[node].get("weight", 0)) for node in graph]
        nx.draw_networkx_nodes(graph, layout, node_size=sizes, node_color="#9ecae1", ax=axis)
        nx.draw_networkx_labels(graph, layout, font_size=8, ax=axis)
        widths = [0.5 + 5 * float(data.get("weight", 0)) for *_, data in graph.edges(data=True)]
        nx.draw_networkx_edges(graph, layout, width=widths, alpha=.65, arrows=graph.is_directed(), ax=axis)
        if graph.is_multigraph():
            edge_labels = {(left, right, key): data.get("relation", "") for left, right, key, data in graph.edges(data=True, keys=True)}
        else:
            edge_labels = {(left, right): data.get("relation", "") for left, right, data in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, layout, edge_labels=edge_labels, font_size=7, ax=axis)
        axis.axis("off")
    axis.set_title(title or str(graph.graph.get("graph_type", "graph")))
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
