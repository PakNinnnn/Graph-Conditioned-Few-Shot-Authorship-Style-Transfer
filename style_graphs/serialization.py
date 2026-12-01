"""Stable JSON serialization for graph artifacts."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import networkx as nx


def graph_to_dict(graph: nx.Graph) -> dict[str, object]:
    nodes = [
        {"id": str(node), **dict(sorted(data.items()))}
        for node, data in sorted(graph.nodes(data=True), key=lambda item: str(item[0]))
    ]
    if graph.is_multigraph():
        edges = [
            {"source": str(left), "target": str(right), "key": str(key), **dict(sorted(data.items()))}
            for left, right, key, data in sorted(graph.edges(data=True, keys=True), key=lambda item: (str(item[0]), str(item[1]), str(item[2])))
        ]
    else:
        edges = [
            {"source": str(left), "target": str(right), **dict(sorted(data.items()))}
            for left, right, data in sorted(graph.edges(data=True), key=lambda item: (str(item[0]), str(item[1]), str(item[2].get("relation", ""))))
        ]
    return {
        "directed": graph.is_directed(), "multigraph": graph.is_multigraph(),
        "graph": dict(sorted(graph.graph.items())), "nodes": nodes, "edges": edges,
    }


def graph_from_dict(payload: dict[str, object]) -> nx.Graph:
    if payload["multigraph"]:
        graph = nx.MultiDiGraph() if payload["directed"] else nx.MultiGraph()
    else:
        graph = nx.DiGraph() if payload["directed"] else nx.Graph()
    graph.graph.update(payload.get("graph", {}))
    for item in payload.get("nodes", []):
        data = dict(item)
        node = data.pop("id")
        graph.add_node(node, **data)
    for item in payload.get("edges", []):
        data = dict(item)
        source, target = data.pop("source"), data.pop("target")
        if graph.is_multigraph():
            graph.add_edge(source, target, key=data.pop("key"), **data)
        else:
            graph.add_edge(source, target, **data)
    return graph


def save_graphs(graphs: dict[str, nx.Graph], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    # Write to a private temp file and rename: parallel processes sharing one cache
    # must never see (or be left with) a half-written file.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with opener(temporary, "wt", encoding="utf-8") as stream:
            json.dump({name: graph_to_dict(graph) for name, graph in sorted(graphs.items())}, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_graphs(path: str | Path) -> dict[str, nx.Graph]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    return {name: graph_from_dict(data) for name, data in payload.items()}
