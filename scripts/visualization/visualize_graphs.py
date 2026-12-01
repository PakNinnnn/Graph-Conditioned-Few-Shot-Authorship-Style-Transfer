#!/usr/bin/env python3
"""Validate graph extraction on hand-written texts and a tiny v8 sample."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from style_graphs import (
    ExtractionConfig, GraphVocabulary, build_all_graphs, build_author_graphs,
    export_frequency_features, graph_to_pyg, load_nlp, save_graphs,
)
from style_graphs.cache import GraphCache
from style_graphs.visualize import draw_graph

FORMAL = (
    "Although the preliminary evidence was limited, the results were consistent. "
    "Therefore, we conducted a second evaluation; however, its interpretation remains cautious."
)
CASUAL = (
    "Okay, so the first test was kinda tiny! But hey, it worked, and we tried it again... "
    "Honestly? I'm still not totally sure, though."
)


def stats(graph):
    return {
        "nodes": graph.number_of_nodes(), "edges": graph.number_of_edges(),
        "node_weight_sum": sum(data.get("weight", 0) for _, data in graph.nodes(data=True)),
        "edge_weight_sum": sum(data.get("weight", 0) for *_, data in graph.edges(data=True)),
    }


def read_sample(path: Path, count: int = 3) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line)["text"] for _, line in zip(range(count), stream)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/blog_authorship_v8/train.jsonl.gz"))
    parser.add_argument("--no-dataset", action="store_true", help="built-in example texts only")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/feature_demo"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = ExtractionConfig(lexical_window=3)
    nlp = load_nlp(config.model_name)
    cache = GraphCache(args.output_dir / "cache")

    examples = {"formal": FORMAL, "casual": CASUAL}
    summaries = {}
    for name, text in examples.items():
        graphs = cache.get_or_build(text, nlp=nlp, config=config)
        save_graphs(graphs, args.output_dir / f"{name}.graphs.json.gz")
        vocabulary = GraphVocabulary.from_graphs(graphs)
        pyg_shapes = {}
        for graph_name, graph in graphs.items():
            draw_graph(graph, args.output_dir / f"{name}.{graph_name}.png", title=f"{name}: {graph_name}")
            data = graph_to_pyg(graph, vocabulary)
            pyg_shapes[graph_name] = {
                "x": list(data.x.shape), "edge_index": list(data.edge_index.shape),
                "edge_attr": list(data.edge_attr.shape),
            }
        summaries[name] = {
            "graphs": {graph_name: stats(graph) for graph_name, graph in graphs.items()},
            "frequency_features": export_frequency_features(graphs), "pyg_shapes": pyg_shapes,
        }

    if not args.no_dataset:
        sample_documents = read_sample(args.dataset, 3)
        author_graphs = build_author_graphs(sample_documents, nlp=nlp, config=config, cache=cache)
        save_graphs(author_graphs, args.output_dir / "sample_author_k3.graphs.json.gz")
        summaries["sample_author_k3"] = {
            "graphs": {name: stats(graph) for name, graph in author_graphs.items()},
            "feature_count": len(export_frequency_features(author_graphs)),
        }
    formal_features, casual_features = summaries["formal"]["frequency_features"], summaries["casual"]["frequency_features"]
    keys = set(formal_features) | set(casual_features)
    summaries["formal_casual_l1_distance"] = sum(abs(formal_features.get(key, 0) - casual_features.get(key, 0)) for key in keys)
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summaries, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
