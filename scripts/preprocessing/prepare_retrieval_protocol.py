#!/usr/bin/env python
"""Freeze the Blog author-retrieval protocol (validation authors; 100 candidates, 3 draws, K = 1/3/5). Deterministic.

    python scripts/preprocessing/prepare_retrieval_protocol.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console
from style_transfer_v1.common import load_config, resolve_path
from style_transfer_v1.data import load_posts
from style_transfer_v1.fair_protocol import exclusive_json, retrieval_manifest, validate_manifest
from style_transfer_v1.phase_a import PROTOCOL


def main():
    console.banner("Blog retrieval protocol", output=console.rel(PROTOCOL))
    if PROTOCOL.exists():
        console.summary(True, "already prepared"); return
    posts = load_posts(resolve_path(load_config(ROOT / "configs/base.json")["data"]["data_dir"]), "validation")
    protocol = retrieval_manifest(posts)
    validate_manifest(protocol, posts)
    exclusive_json(PROTOCOL, protocol)
    console.kv({"authors": len(protocol["authors"]), "protocol sha256": protocol["protocol_sha256"]})
    console.summary(True, "protocol written")


if __name__ == "__main__":
    main()
