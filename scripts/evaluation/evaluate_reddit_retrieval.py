#!/usr/bin/env python
"""Q3: evaluate a Blog-trained (or pretrained) encoder on the frozen Reddit CAV-dev retrieval protocol.

Kinds:
  graph_v2  Phase B v2 run directory (RelationalStyleEncoderV2; word vocabulary from the checkpoint)
  scratch   Q1 from-scratch text run directory (BPE tokenizer re-fitted deterministically on the same texts)
For run-directory kinds the rebuilt model is first checked to reproduce its saved Blog R@1 (K5) exactly.

    CUDA_VISIBLE_DEVICES=0 python scripts/evaluation/evaluate_reddit_retrieval.py --kind graph_v2 --run <dir> --name <label>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from style_transfer_v1 import console
from style_transfer_v1.phase_a import load_matched, load_protocol, load_validation_graphs, retrieval_rows, save_json, summarize

Q = ROOT / "artifacts/style_transfer_v1/encoder_q_v1"
PHASE_B = ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1"


def text_embedder(kind, run, device):
    """Returns embed(texts) -> np.ndarray and an optional saved Blog R@1 K5 for verification."""
    if kind == "scratch":
        sys.path.insert(0, str(ROOT / "scripts/training"))
        from train_text_encoder import build, pad
        res = json.loads((run / "results.json").read_text())
        a = res["args"]
        data = load_matched()
        authors = sorted(data["train"])
        model, encode, _, _ = build(a["encoder"], [r["text"] for au in authors for r in data["train"][au]])
        model.load_state_dict(torch.load(run / "best.pt", map_location=device, weights_only=False)["model"])
        model = model.to(device).eval()
        pad_id = 1 if a["encoder"] == "roberta" else 0

        @torch.no_grad()
        def embed(texts):
            outs = []
            for i in range(0, len(texts), 16):
                ids, mask = pad(encode(texts[i:i + 16]), device, pad_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outs.append(model(ids, mask).float().cpu())
            return torch.cat(outs).numpy()
        return embed, res["native"]["5"]["r1"]["mean"]
    raise ValueError(kind)


def graph_embedder(kind, run, device, with_model=False):
    """Returns embed(records) -> np.ndarray (records: lexical compact graphs) and the saved Blog R@1 K5.
    with_model=True also returns (model, prep, coll) for callers that need internal states (cache_type_states.py)."""
    res = json.loads((run / "results.json").read_text())
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    labels = load_validation_graphs()["vocabulary"]
    n_nodes, edge_labels = len(labels["node_labels"]), labels["edge_labels"]
    if kind == "graph_v2":
        import style_transfer_v1.relational_encoder_v2 as v2
        from style_transfer_v1.relational_encoder_v2 import CharHasher, RelationalStyleEncoderV2, collate, prepare_record
        a = ck["args"]; words = ck["words"]; chars = CharHasher(); edges = sorted(a["edges"])
        rel_rows = next(t.shape[0] for k, t in ck["model"].items() if k.endswith(("rel.weight", "edge_rel.weight")))
        v2.EXTRA_RELATIONS = rel_rows - len(edge_labels)        # checkpoints before the skip family used 2 extra relations
        ft = torch.load(Q / "data/fasttext_table.pt", map_location="cpu", weights_only=False) if "ft" in a["lexical"].split("+") else None
        model = RelationalStyleEncoderV2(n_nodes, len(edge_labels), [l.startswith("dep:") for l in edge_labels], word_vocab=len(words) + 2,
                                         ft_vectors=ft["vectors"] if ft else None,
                                         lexical=a["lexical"], edges=edges, message=a["message"], readout=a["readout"],
                                         layers=a["layers"], hidden=a["hidden"], syntax=a.get("syntax") or (), mixer=a.get("mixer", "graph"),
                                         pos_init=a.get("pos_init", "normal")).to(device)
        prep = lambda r: prepare_record(r, edges=edges, words=words, chars=chars, edge_labels=edge_labels, scramble=a["scramble"],
                                        ft_index=ft["index"] if ft else None, syntax=a.get("syntax") or (),
                                        token_sentence=(a.get("mixer") or "").startswith("hier_transformer"))
        coll = lambda gs: collate(gs, device)
        fwd = lambda b: model(b)
    model.load_state_dict(ck["model"]); model.eval()

    @torch.no_grad()
    def embed(records):
        out = []
        for i in range(0, len(records), 32):
            out.append(fwd(coll([prep(r) for r in records[i:i + 32]])).float().cpu())
        return torch.cat(out).numpy()
    saved = res["native"]["5"]["r1"]["mean"] if res.get("native") else None   # None: encoder trained without the Blog protocol (Reddit in-domain)
    if with_model:
        return embed, saved, model, prep, coll
    return embed, saved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["graph_v2", "scratch"])
    ap.add_argument("--run", help="run directory")
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    out = Q / f"reddit_eval/{args.name}.json"
    console.banner("Reddit (CAV dev) retrieval", model=args.name, kind=args.kind)
    if out.exists():
        console.summary(True, "already evaluated"); return
    started = time.perf_counter()
    protocol = json.loads((Q / "protocol/reddit_dev_retrieval.json").read_text())
    ids = sorted(protocol["texts"])
    check, blog_summary = None, None
    if args.kind == "graph_v2":
        run = Path(args.run)
        embed, saved = graph_embedder(args.kind, run, args.device)
        lex = torch.load(PHASE_B / "data/lexical_graphs.pt", map_location="cpu", weights_only=False)["val"]
        blog_ids = sorted(lex)
        blog = retrieval_rows(load_protocol(), dict(zip(blog_ids, embed([lex[p] for p in blog_ids]))))
        blog_summary = summarize(blog)                   # Blog validation retrieval (cross-domain for a Reddit-trained encoder)
        check = (blog_summary["5"]["r1"]["mean"], saved) if saved is not None else None
        reddit_graphs = torch.load(Q / "data/reddit_dev_graphs.pt", map_location="cpu", weights_only=False)["graphs"]
        vec = embed([reddit_graphs[p] for p in ids])
    else:
        embed, saved = text_embedder(args.kind, Path(args.run), args.device)
        if saved is not None:
            val = load_validation_graphs()["texts"]
            bids = sorted(val)
            check = (summarize(retrieval_rows(load_protocol(), dict(zip(bids, embed([val[p] for p in bids])))))["5"]["r1"]["mean"], saved)
        vec = embed([protocol["texts"][p] for p in ids])
    if check:
        console.check("rebuilt model reproduces saved Blog R@1 K5", abs(check[0] - check[1]) < 2e-3, f"{check[0]:.4f} vs saved {check[1]:.4f}")
        if abs(check[0] - check[1]) >= 2e-3:
            raise SystemExit("reconstruction mismatch")
    if not np.isfinite(vec).all():
        raise SystemExit("non-finite embeddings")
    rows = retrieval_rows(protocol, dict(zip(ids, vec)))
    summ = summarize(rows)
    console.table([{"track": "Reddit CAV dev", **{f"R@1 K{k}": summ[str(k)]["r1"]["mean"] for k in (1, 3, 5)}, "MRR K5": summ["5"]["mrr"]["mean"]}])
    save_json(out, {"schema": "q3_reddit_eval_v1", "model": args.name, "kind": args.kind, "run": args.run, "summary": summ, "rows": rows,
                    "blog_reproduction": check, "blog_summary": blog_summary, "protocol_sha256": protocol["protocol_sha256"], "seconds": time.perf_counter() - started})
    console.summary(True, f"{args.name}: Reddit R@1 K5 {summ['5']['r1']['mean']:.4f}")


if __name__ == "__main__":
    main()
