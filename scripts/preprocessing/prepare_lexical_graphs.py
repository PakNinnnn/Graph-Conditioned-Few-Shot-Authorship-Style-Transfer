#!/usr/bin/env python
"""Phase B wave 1: rebuild the matched graphs WITH token surface forms and ALL edge families.

Same graph builder (rich_post + matched vocabulary), so node order and labels are identical to the
fairness records (verified on a sample). Added per record:
  tokens     surface form of every token node (original case), aligned with node indices
  all edge families kept: 1 sequential (next/previous), 2 dependency, 3 hierarchy
Splits: matched training-fit and internal-dev posts (texts from matched_blog.pt) and the frozen
validation-protocol posts. Word vocabularies are fitted later on the training split only.

    python scripts/preprocessing/prepare_lexical_graphs.py --workers 32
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
from style_transfer_v1.phase_a import load_matched, load_protocol, load_validation_graphs

OUT = ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1/data/lexical_graphs.pt"
_W = {}


def _init(vocabulary):
    from style_graphs import load_nlp
    from style_graphs.vocabulary import ViewVocabulary
    torch.set_num_threads(1)
    _W.update(nlp=load_nlp(), vocab=ViewVocabulary.from_dict(vocabulary))


def _parse(item):
    key, text = item
    from style_transfer_v1.graph_text_data import encode_rich_post, rich_post
    doc = _W["nlp"](text)
    g = encode_rich_post(rich_post(doc), _W["vocab"])
    return key, {"x": g.x.numpy().astype(np.float16), "node_id": g.node_id.numpy().astype(np.int16),
                 "edge_index": g.edge_index.numpy().astype(np.int32), "edge_type": g.edge_type.numpy().astype(np.int16),
                 "edge_family": g.edge_family.numpy().astype(np.int8), "tokens": [t.text for t in doc if not t.is_space]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    console.banner("lexical graphs (tokens + all edge families)", output=console.rel(OUT), workers=args.workers)
    if OUT.exists():
        console.summary(True, "already prepared; nothing to do"); return
    matched, val, protocol = load_matched(), load_validation_graphs(), load_protocol()
    items = []
    for split in ("train", "dev"):
        for a, rows in matched[split].items():
            for i, r in enumerate(rows):
                items.append(((split, a, i), r["text"]))
    items += [(("val", p, 0), t) for p, t in sorted(val["texts"].items())]
    console.kv({"train posts": sum(k[0] == "train" for k, _ in items), "dev posts": sum(k[0] == "dev" for k, _ in items),
                "validation posts": sum(k[0] == "val" for k, _ in items)})
    started = time.perf_counter()
    from tqdm.auto import tqdm
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(val["vocabulary"],)) as pool:
        parsed = dict(tqdm(pool.imap(_parse, items, chunksize=32), total=len(items), desc="parse", unit="post"))
    console.kv({"seconds": round(time.perf_counter() - started, 1)})

    console.section("Consistency with existing records")
    ok, checked = 0, 0
    for (split, a, i), _ in items[:: max(1, len(items) // 500)]:
        new = parsed[(split, a, i)]
        old = matched[split][a][i]["graph"] if split != "val" else val["graphs"][a]
        same = (np.array_equal(new["node_id"], old["node_id"]) and np.array_equal(new["x"], old["x"])
                and len(new["tokens"]) == int((new["x"][:, 4:7].astype(np.float32).sum(1) > 0).sum()))
        ok += same; checked += 1
    console.check("node ids / features identical, tokens aligned", ok == checked, f"{ok}/{checked}")
    if ok != checked:
        raise SystemExit("reparse differs from existing records")
    out = {"schema": "phaseB_lexical_graphs_v1", "protocol_sha256": protocol["protocol_sha256"], "vocabulary": val["vocabulary"],
           "train": {}, "dev": {}, "val": {}}
    for (split, a, i), rec in parsed.items():
        if split == "val":
            out["val"][a] = rec
        else:
            out[split].setdefault(a, []).append({**rec, "post_id": matched[split][a][i]["post_id"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, OUT)
    console.output(console.rel(OUT), "lexical graphs")
    console.summary(True, f"{len(parsed)} posts")


if __name__ == "__main__":
    main()
