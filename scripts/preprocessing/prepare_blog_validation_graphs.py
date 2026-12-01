#!/usr/bin/env python
"""Phase A0: parse every post used by the frozen retrieval protocol into a compact graph record.

Same construction as the fairness evaluator's native graph input (rich_post + matched vocabulary,
no token-length exclusion), but ALL edge families are kept (sequential, dependency, hierarchy) so that
later probes can select families explicitly. Output is written once and never overwritten.

    python scripts/preprocessing/prepare_blog_validation_graphs.py --workers 32
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from style_transfer_v1 import console
from style_transfer_v1.common import load_config, resolve_path
from style_transfer_v1.data import load_posts
from style_transfer_v1.fair_protocol import file_digest, validate_manifest
from style_transfer_v1.phase_a import PHASE, PROTOCOL, load_protocol, load_vocabulary, protocol_post_ids

_W = {}


def _init(vocabulary):
    from style_graphs import load_nlp
    from style_graphs.vocabulary import ViewVocabulary
    torch.set_num_threads(1)
    _W.update(nlp=load_nlp(), vocab=ViewVocabulary.from_dict(vocabulary))


def _parse(item):
    post_id, text = item
    from style_transfer_v1.graph_text_data import encode_rich_post, rich_post
    g = encode_rich_post(rich_post(_W["nlp"](text)), _W["vocab"])
    return post_id, {"x": g.x.numpy().astype(np.float16), "node_id": g.node_id.numpy().astype(np.int16),
                     "edge_index": g.edge_index.numpy().astype(np.int32), "edge_type": g.edge_type.numpy().astype(np.int16),
                     "edge_family": g.edge_family.numpy().astype(np.int8)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    out = PHASE / "data/validation_graphs.pt"
    console.banner("validation graphs", output=console.rel(out), workers=args.workers)
    if out.exists():
        console.summary(True, "already prepared; nothing to do"); return

    console.section("1. Protocol posts")
    protocol = load_protocol()
    cfg = load_config(str(ROOT / "configs/base.json"))
    posts = load_posts(resolve_path(cfg["data"]["data_dir"]), "validation")
    validate_manifest(protocol, posts)
    lookup = {r["post_id"]: r["text"] for rows in posts.values() for r in rows}
    ids = protocol_post_ids(protocol)
    console.kv({"authors": len(protocol["authors"]), "unique posts": len(ids), "protocol sha256": protocol["protocol_sha256"][:16]})

    console.section("2. Parse")
    started = time.perf_counter()
    vocabulary = load_vocabulary()
    from tqdm.auto import tqdm
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(vocabulary,)) as pool:
        graphs = dict(tqdm(pool.imap(_parse, [(p, lookup[p]) for p in ids], chunksize=16), total=len(ids), desc="parse", unit="post"))
    tokens = [int((g["x"][:, 4:7].astype(np.float32).sum(1) > 0).sum()) for g in graphs.values()]
    console.kv({"seconds": round(time.perf_counter() - started, 1), "tokens per post (mean / max)": f"{np.mean(tokens):.1f} / {max(tokens)}",
                "posts > 400 tokens (outside training range)": f"{sum(t > 400 for t in tokens)} ({np.mean([t > 400 for t in tokens]):.1%})"})

    console.section("3. Save")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "phaseA_validation_graphs_v1", "protocol_sha256": protocol["protocol_sha256"],
                "protocol_file_sha256": file_digest(PROTOCOL), "edge_families": "all (1 sequential, 2 dependency, 3 hierarchy)",
                "vocabulary": vocabulary, "graphs": graphs, "texts": {p: lookup[p] for p in ids}}, out)
    console.check("all protocol posts parsed", len(graphs) == len(ids), f"{len(graphs)}/{len(ids)}")
    console.output(console.rel(out), "graphs")
    console.summary(True, f"{len(graphs)} validation graphs")


if __name__ == "__main__":
    main()
