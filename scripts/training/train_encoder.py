#!/usr/bin/env python
"""Phase B wave 1+: train/evaluate one configuration of RelationalStyleEncoderV2 (information x relations x depth).

Recipe identical to train_relational.py (matched Blog-only fit authors; step-addressed 48 authors x 2 posts;
symmetric InfoNCE tau 0.05; AdamW 2e-3 wd 0.01; 100-step warm-up, linear decay to 5%; clip 1.0; 2,000 steps;
selection by 1,500 fixed internal-dev triplets every 200 steps, patience 6). Word vocabulary fitted on the
training-fit posts only. Evaluation: frozen development retrieval protocol (native), frozen topic-controlled
track, dependency-attachment sensitivity (test-time scramble, when dependency edges are used), geometry.

    python scripts/training/train_encoder.py --lexical word+char --edges dep hier --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from style_transfer_v1 import console
from style_transfer_v1.fair_protocol import file_digest
from style_transfer_v1.graph_contrastive import blog_triplets, info_nce
from style_transfer_v1.phase_a import dev_map, load_protocol, paired, retrieval_rows, summarize
from style_transfer_v1.relational_encoder_v2 import CharHasher, RelationalStyleEncoderV2, collate, fit_word_vocabulary, prepare_record

PHASE_B = ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1"
sys.path.insert(0, str(Path(__file__).parent))
from geometry import geometry  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexical", choices=["none", "word", "char", "word+char", "ft", "ft+char", "ft+word+char"], default="none")
    ap.add_argument("--edges", nargs="*", choices=["dep", "hier", "seq", "sent", "skip", "disc", "clause", "rep"], default=["dep", "hier"])
    ap.add_argument("--message", choices=["relgate", "endpoint", "attention"], default="endpoint")
    ap.add_argument("--readout", choices=["moments", "edge"], default="edge")
    ap.add_argument("--mixer", choices=["graph", "transformer", "hier_transformer", "transformer_nested", "hier_transformer_nested",
                                        "local_attention", "conv"], default="graph",
                    help="no-graph controls with identical inputs/readout: attention over the token sequence (flat) or token->sentence->post")
    ap.add_argument("--pos-init", choices=["normal", "small", "none"], default="normal",
                    help="sequence mixers only: position-embedding init N(0,1) (legacy default, waves 11-12), N(0,0.02) (BERT), or none (conv/local)")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=52)
    ap.add_argument("--syntax", nargs="*", choices=["arcgeo", "tree", "sngram"], default=[],
                    help="wave 8: tree annotations order cannot supply (recomputed from scrambled trees under --scramble)")
    ap.add_argument("--scramble", action="store_true", help="control: dependency attachments scrambled in training AND evaluation")
    ap.add_argument("--temperature", type=float, default=0.05, help="InfoNCE temperature (0.05 = matched recipe)")
    ap.add_argument("--batch-authors", type=int, default=48, help="authors per step (48 = matched recipe)")
    ap.add_argument("--lr", type=float, default=2e-3, help="peak learning rate (2e-3 = matched recipe)")
    ap.add_argument("--seed", type=int, default=20261117, help="initialisation + batch order")
    ap.add_argument("--selection-seed", type=int, default=20261117, help="internal-dev selection triplets (kept fixed across seeds)")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--selection", choices=["triplets", "map"], default="triplets",
                    help="checkpoint selection: 1,500 sampled internal-dev triplets (original) or leave-one-out MAP over all internal-dev posts")
    ap.add_argument("--forward-batch", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data", default=str(PHASE_B / "data/lexical_graphs.pt"), help="lexical graph dataset (matched default; *_p32 for the larger manifest)")
    ap.add_argument("--max-rank", type=int, help="nested cap: keep training posts with rank < N (larger manifest only)")
    ap.add_argument("--name")
    ap.add_argument("--ft-extended", action="store_true",
                    help="fastText table = Stage 1 table + the shared append-only extension (relational_conditioning.FastTextTable); "
                         "needed for corpora with tokens outside the Stage 1 table (Reddit in-domain). Default: Stage 1 table only")
    ap.add_argument("--eval-only", action="store_true", help="skip training; evaluate the run's saved best.pt (recovery after an evaluation crash)")
    args = ap.parse_args()
    edges = sorted(args.edges)
    name = args.name or (f"v2_{args.message}_{args.readout}_L{args.layers}_lex-{args.lexical}_e-{'+'.join(edges) or 'none'}"
                         f"{'_scrambled' if args.scramble else ''}{'' if args.temperature == 0.05 else f'_t{args.temperature:g}'}_s{args.seed}")
    out = PHASE_B / "runs" / name
    console.banner("relational encoder v2", cell=name, device=args.device)
    if (out / "results.json").exists():
        console.summary(True, "already complete; refusing to overwrite"); return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    started = time.perf_counter()

    console.section("1. Data")
    data = torch.load(args.data, map_location="cpu", weights_only=False)
    protocol = load_protocol()
    labels = data["vocabulary"]["edge_labels"]
    words = fit_word_vocabulary([r["tokens"] for rows in data["train"].values() for r in rows])
    if args.eval_only:                                   # evaluate with the exact vocabulary the run was trained with
        ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        words = ck["words"]
    chars = CharHasher()
    ft = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/fasttext_table.pt", map_location="cpu", weights_only=False) \
        if "ft" in args.lexical.split("+") else None
    if ft is not None and args.ft_extended:              # same index/vectors the Stage 2 conditioning uses (base rows unchanged)
        from style_transfer_v1.relational_conditioning import FastTextTable
        table = FastTextTable()
        table.cover(t for s in ("train", "dev") for rows in data[s].values() for r in rows for t in r["tokens"])
        ft = {"index": table.index, "vectors": table.vectors}
    ft_index = ft["index"] if ft else None
    prep = lambda r: prepare_record(r, edges=edges, words=words, chars=chars, edge_labels=labels, scramble=args.scramble, ft_index=ft_index, syntax=args.syntax,
                                  token_sentence=args.mixer.startswith("hier_transformer"))
    if args.max_rank is not None:
        data["train"] = {a: [r for r in rows if r["rank"] < args.max_rank] for a, rows in data["train"].items()}
    data["train"] = {a: rows for a, rows in data["train"].items() if len(rows) >= 2}
    train = {a: [prep(r) for r in rows] for a, rows in data["train"].items()}
    dev = {a: [{"post_id": r["post_id"], "g": prep(r)} for r in rows] for a, rows in data["dev"].items()}
    val_ids = sorted(data["val"])
    val = [prep(data["val"][p]) for p in val_ids]
    authors = sorted(train)
    console.kv({"training authors / posts": f"{len(train):,} / {sum(len(v) for v in train.values()):,}",
                "data": Path(args.data).name + (f" (rank < {args.max_rank})" if args.max_rank is not None else ""),
                "word vocabulary (train-fit)": len(words), "edges": edges or "none", "lexical": args.lexical,
                "dependency attachments": "SCRAMBLED (control)" if args.scramble else "original", "syntax annotations": args.syntax or "none", "prep seconds": round(time.perf_counter() - started, 1)})

    console.section("2. Model")
    model = RelationalStyleEncoderV2(len(data["vocabulary"]["node_labels"]), len(labels), [l.startswith("dep:") for l in labels],
                                     word_vocab=len(words) + 2, lexical=args.lexical, edges=edges, message=args.message, ft_vectors=ft["vectors"] if ft else None,
                                     readout=args.readout, layers=args.layers, hidden=args.hidden, syntax=args.syntax, mixer=args.mixer,
                                     pos_init=args.pos_init).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    lex_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("word_embedding", "char_embedding")))
    console.kv({"parameters": params, "of which lexical embeddings": lex_params, "layers (hops)": args.layers})

    def embed(graphs):
        return torch.cat([model(collate(graphs[i:i + args.forward_batch], args.device)) for i in range(0, len(graphs), args.forward_batch)])

    triplets = blog_triplets(dev, 1500, args.selection_seed)   # fixed selection set across training seeds
    dev_rows = [r for a in sorted(dev) for r in dev[a]]
    dev_index = {r["post_id"]: i for i, r in enumerate(dev_rows)}

    dev_authors = [a for a in sorted(dev) for _ in dev[a]]

    @torch.no_grad()
    def dev_score():
        """Returns (selection score, all dev metrics)."""
        model.eval()
        raw = embed([r["g"] for r in dev_rows]).float()
        v = F.normalize(raw, dim=1).cpu()
        m = [float(v[dev_index[a["post_id"]]] @ (v[dev_index[p["post_id"]]] - v[dev_index[n["post_id"]]])) for a, p, n in triplets]
        metrics = {"dev_triplet_acc": sum(1. if x > 0 else .5 if x == 0 else 0. for x in m) / len(m), **{f"dev_{k}": x for k, x in dev_map(raw, dev_authors).items()}}
        model.train()
        return metrics["dev_map" if args.selection == "map" else "dev_triplet_acc"], metrics

    if args.eval_only:                                   # training finished earlier; its curve was not saved
        state = {"best": None, "best_step": ck["step"], "stale": None, "curve": None, "eval_only": True}
        console.kv({"eval only": "loaded best.pt", "best step": ck["step"]})
    else:
        console.section("3. Train")
        from tqdm.auto import tqdm
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
        state = {"best": -1., "best_step": 0, "stale": 0, "curve": []}
        model.train()
        bar = tqdm(range(args.max_steps), desc="train", unit="step")
        for step in bar:
            rng = random.Random(f"{args.seed}:batch:{step}")
            chosen = rng.sample(authors, args.batch_authors)
            idx = [rng.sample(range(len(train[a])), 2) for a in chosen]      # same draws as sampling the post rows
            graphs = [train[a][i] for a, pair in zip(chosen, idx) for i in pair]
            opt.zero_grad(set_to_none=True)
            values = embed(graphs)
            a, b = values[::2], values[1::2]
            pos = torch.arange(len(chosen), device=args.device)
            loss = (info_nce(a, b, pos, chosen, chosen, args.temperature) + info_nce(b, a, pos, chosen, chosen, args.temperature)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1., (step + 1) / 100) * max(.05, 1. - step / args.max_steps)
            opt.step()
            s = step + 1
            if s % args.eval_every and s != args.max_steps:
                continue
            score, metrics = dev_score()
            improved = score > state["best"] + 1e-4
            state["stale"] = 0 if improved else state["stale"] + 1
            state["curve"].append({"step": s, "loss": float(loss.detach()), **metrics})
            bar.set_postfix(loss=f"{float(loss.detach()):.3f}", dev=f"{score:.4f}")
            if improved:
                state.update(best=score, best_step=s)
                torch.save({"model": model.state_dict(), "args": vars(args), "step": s, "words": words}, out / "best.pt")
            if state["stale"] >= args.patience:
                break
        bar.close()
        console.kv({f"best internal-dev {args.selection}": state["best"], "best step": state["best_step"]})

    if not data["val"]:                                  # corpus without the Blog validation protocol (e.g. Reddit in-domain):
        console.section("4. Save (no Blog validation protocol; held-out retrieval is evaluated separately)")
        result = {"schema": "phaseB_cell_v2", "cell": name, "args": vars(args), "parameters": params, "lexical_parameters": lex_params,
                  "training": state, "native": None, "seconds": time.perf_counter() - started, "word_vocabulary": len(words),
                  "code": {"relational_encoder_v2.py": file_digest(ROOT / "style_transfer_v1/relational_encoder_v2.py"), "trainer": file_digest(__file__)},
                  "official_test_authors_used": 0}
        with (out / "results.json").open("x") as f:
            json.dump(result, f, indent=1)
        console.summary(True, f"{name}: best internal-dev {args.selection} {state['best']} at step {state['best_step']}")
        return

    console.section("4. Evaluate (best checkpoint)")
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=False)["model"])
    model.eval()
    with torch.no_grad():
        vec = embed(val).float().cpu()
        rows = retrieval_rows(protocol, dict(zip(val_ids, vec.numpy())))
        track = set(json.loads((PHASE_B / "protocol/topic_track.json").read_text())["episodes"])
        trows = [r for r in rows if f"{r['repeat']}:{r['author']}" in track]
        sens = None
        if "dep" in edges and not args.scramble:
            sval = [prepare_record(data["val"][p], edges=edges, words=words, chars=chars, edge_labels=labels, scramble=True, ft_index=ft_index, syntax=args.syntax) for p in val_ids]
            svec = embed(sval).float().cpu()
            srows = retrieval_rows(protocol, dict(zip(val_ids, svec.numpy())))
            sens = {"mean_cosine_to_original": float(F.cosine_similarity(svec, vec).mean()),
                    "paired_scrambled_minus_original": {f"K{k}": paired(srows, rows, k) for k in (1, 5)}}
        geo = geometry(embed([r["g"] for r in dev_rows]).float().cpu(), [a for a in sorted(dev) for _ in dev[a]])
    summ, tsumm = summarize(rows), summarize(trows)
    console.table([{"track": t, **{f"R@1 K{k}": s[str(k)]["r1"]["mean"] for k in (1, 3, 5)}} for t, s in (("native", summ), ("topic-controlled", tsumm))])
    if sens:
        d = sens["paired_scrambled_minus_original"]["K5"]
        console.kv({"test-time scramble Δ R@1 K5": f"{d['mean']*100:+.2f} [{d['ci95'][0]*100:+.2f}, {d['ci95'][1]*100:+.2f}]"})
    console.kv({k: round(v, 4) for k, v in geo.items()})
    result = {"schema": "phaseB_cell_v2", "cell": name, "args": vars(args), "parameters": params, "lexical_parameters": lex_params,
              "training": state, "native": summ, "topic_controlled": tsumm, "attachment_sensitivity": sens,
              "geometry_internal_dev": geo, "rows": rows, "protocol_sha256": protocol["protocol_sha256"],
              "seconds": time.perf_counter() - started, "word_vocabulary": len(words),
              "code": {"relational_encoder_v2.py": file_digest(ROOT / "style_transfer_v1/relational_encoder_v2.py"), "trainer": file_digest(__file__)},
              "official_test_authors_used": 0}
    with (out / "results.json").open("x") as f:
        json.dump(result, f, indent=1)
    console.summary(True, f"{name}: R@1 K5 native {summ['5']['r1']['mean']:.4f}, topic {tsumm['5']['r1']['mean']:.4f} "
                          f"({console.format_seconds(time.perf_counter() - started)})")


if __name__ == "__main__":
    main()
