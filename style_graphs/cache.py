"""Per-document graph cache keyed by text, model, schema, and configuration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .extractors import SCHEMA_VERSION, ExtractionConfig, build_all_graphs
from .serialization import load_graphs, save_graphs


class GraphCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, text: str, config: ExtractionConfig) -> str:
        payload = json.dumps({"schema": SCHEMA_VERSION, "config": config.to_dict(), "text": text}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def get_or_build(self, text: str, *, nlp=None, config: ExtractionConfig | None = None):
        config = config or ExtractionConfig()
        path = self.root / f"{self.key(text, config)}.json.gz"
        if path.exists():
            return load_graphs(path)
        graphs = build_all_graphs(text, nlp=nlp, config=config)
        save_graphs(graphs, path)
        return graphs
