#!/usr/bin/env python
"""PAN20 (long documents): train a CHUNK encoder (RelationalStyleEncoderV2: graph or sequence mixer) and evaluate stories.

Same model, inputs and recipe as the Blog operating point (width 128, 2 layers, 192 authors per step, InfoNCE tau 0.05,
AdamW, warm-up + linear decay, clip 1.0, MAP selection with patience 10). PAN-specific:
  training units  chunks (<= 400 parser tokens, sentence-aligned) of the fit authors' stories; per story a fixed seeded
                  subset of --chunks-per-story chunks (Blog-scale data in memory)
  positives       two chunks of the same author from DIFFERENT stories (same-story chunks share plot and characters)
  selection       leave-one-out MAP over internal-dev chunks: one (middle) chunk per dev story, so no same-story pairs
  evaluation      story vector = mean of unit chunk vectors over ALL chunks of the story ("split, encode, aggregate");
                  PAN validation protocol (1 query story vs. K = 1/3/5 profile stories, 100 candidates); native and
                  cross-fandom tracks
Word vocabulary fitted on the training chunks only; fastText table = pan20_v1/data/fasttext_table.pt.
Wave P2b long-text options (longtext.py): --dialogue-flag, --register-edges, --register-readout, --entity-chains real|shuf,
--chunk-tokens 800 (shards_t800). All off by default = the P1/P2a encoder.

    CUDA_VISIBLE_DEVICES=0 python scripts/training/train_pan_encoder.py --lexical ft+word+char --edges hier seq --name pan_full_hierseq_s20261117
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
sys.path.insert(0, str(ROOT / "scripts/preprocessing"))

import numpy as np
import torch
from torch.nn import functional as F

from style_transfer_v1 import console
from style_transfer_v1.fair_protocol import file_digest
from style_transfer_v1.graph_contrastive import info_nce
from style_transfer_v1.phase_a import dev_map, retrieval_rows, summarize
from style_transfer_v1.relational_encoder_v2 import CharHasher, RelationalStyleEncoderV2, collate, fit_word_vocabulary
from geometry import geometry  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import longtext  # noqa: E402
from pan_common import P, load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lexical", choices=["none", "word+char", "ft+word+char"], default="ft+word+char")
    ap.add_argument("--edges", nargs="*", choices=["dep", "hier", "seq", "rep"], default=["hier", "seq"])
    ap.add_argument("--mixer", choices=["graph", "transformer_nested", "hier_transformer_nested", "local_attention", "conv"], default="graph")
    ap.add_argument("--pos-init", choices=["normal", "small", "none"], default="small", help="sequence mixers only (wave-13 fair default)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch-authors", type=int, default=192)
    ap.add_argument("--chunks-per-story", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--forward-batch", type=int, default=32)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--name", required=True)
    ap.add_argument("--smoke", action="store_true", help="few steps on few authors; nothing written")
    ap.add_argument("--dialogue-flag", action="store_true", help="P2b B1a: dialogue flag as a node input")
    ap.add_argument("--register-edges", action="store_true", help="P2b B1b: register-typed seq/hier edges + attribution edges (graph only)")
    ap.add_argument("--register-readout", action="store_true", help="P2b B1c: narration / dialogue token pools")
    ap.add_argument("--entity-chains", choices=["none", "real", "shuf"], default="none", help="P2b B2: character-reference edges (graph only)")
    ap.add_argument("--chunk-tokens", type=int, choices=[400, 800], default=400, help="P2b B3: chunk length (shards_t800)")
    args = ap.parse_args()
    edges = sorted(args.edges) if args.mixer == "graph" else []
    lt = longtext.options(vars(args))
    if args.mixer != "graph" and (lt["register_edges"] or lt["entity_chains"] != "none"):
        raise ValueError("register edges / entity chains are graph-only")
    out = P / "runs" / args.name
    console.banner("PAN20 · chunk encoder", run=args.name, device=args.device)
    if (out / "results.json").exists():
        console.summary(True, "already complete; refusing to overwrite"); return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    started = time.perf_counter()

    console.section("1. Data")
    fit, dev, val = (load_split(s, args.chunk_tokens) for s in ("fit", "dev", "val"))
    if args.smoke:
        keep = sorted({s["author"] for s in fit})[:400]
        fit = [s for s in fit if s["author"] in keep]
    protocol = json.loads((P / "protocol/retrieval.json").read_text())
    track = set(json.loads((P / "protocol/cross_fandom_track.json").read_text())["episodes"])
    labels = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt", map_location="cpu",
                        weights_only=False)["vocabulary"]["edge_labels"]
    train_chunks = {}                                                    # author -> list of (story index, chunk record)
    for si, s in enumerate(fit):
        r = random.Random(f"20261117:chunks:{s['sha']}")                 # fixed per story, identical for every training seed
        pick = sorted(r.sample(range(len(s["chunks"])), min(args.chunks_per_story, len(s["chunks"]))))
        train_chunks.setdefault(s["author"], []).extend((si, s["chunks"][i]) for i in pick)
    words = fit_word_vocabulary([c["tokens"] for rows in train_chunks.values() for _, c in rows])
    chars = CharHasher()
    ft = torch.load(P / "data/fasttext_table.pt", map_location="cpu", weights_only=False) if "ft" in args.lexical.split("+") else None
    if longtext.active(lt):
        for split in (fit, dev, val):
            longtext.annotate(split)
    prep = longtext.make_prep(vars(args), words, chars, labels, ft)
    lt_kwargs, model_edges = longtext.model_kwargs(lt, edges)
    train = {a: [(si, prep(c)) for si, c in rows] for a, rows in train_chunks.items()}
    authors = sorted(a for a, rows in train.items() if len({si for si, _ in rows}) >= 2)
    dev_rows = [(s["author"], prep(s["chunks"][len(s["chunks"]) // 2])) for s in dev]
    console.kv({"fit authors / stories / training chunks": f"{len(authors):,} / {len(fit):,} / {sum(len(v) for v in train.values()):,}",
                "dev selection chunks (1 per story)": len(dev_rows), "validation stories": len(val),
                "word vocabulary (train-fit)": len(words), "edges / mixer": f"{model_edges or 'none'} / {args.mixer}", "long-text options": {k: v for k, v in lt.items() if v not in (False, "none", 400)} or "none", "prep seconds": round(time.perf_counter() - started, 1)})

    console.section("2. Model")
    model = RelationalStyleEncoderV2(224, len(labels), [l.startswith("dep:") for l in labels], word_vocab=len(words) + 2, lexical=args.lexical,
                                     edges=model_edges, message="endpoint", ft_vectors=ft["vectors"] if ft else None, readout="edge",
                                     layers=args.layers, hidden=args.hidden, syntax=(), mixer=args.mixer,
                                     pos_init=args.pos_init if args.mixer != "graph" else "normal", **lt_kwargs).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    console.kv({"parameters": params})

    def embed(graphs):
        return torch.cat([model(collate(graphs[i:i + args.forward_batch], args.device)) for i in range(0, len(graphs), args.forward_batch)])

    @torch.no_grad()
    def dev_score():
        model.eval()
        m = dev_map(embed([g for _, g in dev_rows]).float(), [a for a, _ in dev_rows])
        model.train()
        return m["map"], {f"dev_{k}": v for k, v in m.items()}

    console.section("3. Train")
    from tqdm.auto import tqdm
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    state = {"best": -1., "best_step": 0, "stale": 0, "curve": []}
    steps = 30 if args.smoke else args.max_steps
    model.train()
    bar = tqdm(range(steps), desc="train", unit="step")
    for step in bar:
        rng = random.Random(f"{args.seed}:batch:{step}")
        chosen = rng.sample(authors, min(args.batch_authors, len(authors)))
        graphs = []
        for a in chosen:                                                 # two chunks from two DIFFERENT stories
            rows = train[a]
            s1, s2 = rng.sample(sorted({si for si, _ in rows}), 2)
            graphs += [rng.choice([g for si, g in rows if si == s1]), rng.choice([g for si, g in rows if si == s2])]
        opt.zero_grad(set_to_none=True)
        values = embed(graphs)
        a_, b_ = values[::2], values[1::2]
        pos = torch.arange(len(chosen), device=args.device)
        loss = (info_nce(a_, b_, pos, chosen, chosen, 0.05) + info_nce(b_, a_, pos, chosen, chosen, 0.05)) / 2
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1., (step + 1) / 100) * max(.05, 1. - step / steps)
        opt.step()
        s = step + 1
        if s % (10 if args.smoke else args.eval_every) and s != steps:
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
    console.kv({"best internal-dev MAP": state["best"], "best step": state["best_step"]})

    console.section("4. Evaluate stories (best checkpoint; mean of unit chunk vectors)")
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=False)["model"])
    model.eval()
    with torch.no_grad():
        story_vec = {}
        for s in tqdm(val, desc="val stories", unit="story", leave=False):
            v = F.normalize(embed([prep(c) for c in s["chunks"]]).float(), dim=1)
            story_vec[s["sha"]] = v.mean(0).cpu().numpy()
        rows = retrieval_rows(protocol, story_vec)
        geo = geometry(embed([g for _, g in dev_rows]).float().cpu(), [a for a, _ in dev_rows])
    summ, tsumm = summarize(rows), summarize([r for r in rows if f"{r['repeat']}:{r['author']}" in track])
    console.table([{"track": t, **{f"R@1 K{k}": round(s_[str(k)]["r1"]["mean"], 4) for k in (1, 3, 5)}} for t, s_ in (("native", summ), ("cross-fandom", tsumm))])
    if args.smoke:
        assert args.name.startswith("smoke"), "smoke runs must be named smoke_*"
    result = {"schema": "pan20_chunk_encoder_v1", "cell": args.name, "args": vars(args), "parameters": params, "training": state,
              "native": summ, "cross_fandom": tsumm, "geometry_internal_dev": geo, "rows": rows, "protocol_sha256": protocol["protocol_sha256"],
              "word_vocabulary": len(words), "seconds": time.perf_counter() - started, "official_test_authors_used": 0,
              "code": {"relational_encoder_v2.py": file_digest(ROOT / "style_transfer_v1/relational_encoder_v2.py"), "trainer": file_digest(__file__),
                       "longtext.py": file_digest(ROOT / "scripts/preprocessing/longtext.py")}}
    with (out / "results.json").open("x") as f:
        json.dump(result, f, indent=1)
    console.summary(True, f"{args.name}: story R@1 K5 native {summ['5']['r1']['mean']:.4f}, cross-fandom {tsumm['5']['r1']['mean']:.4f} "
                          f"({console.format_seconds(time.perf_counter() - started)})")


if __name__ == "__main__":
    main()
