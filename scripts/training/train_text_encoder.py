#!/usr/bin/env python
"""Q1 (equal priors): train a text encoder FROM SCRATCH on exactly the matched Blog data and recipe.

Encoders (all randomly initialised; no pretrained weights, no pretrained tokenizer merges):
  bpe_small   byte-level BPE (8K vocabulary fitted on training-fit texts only) + 2-layer transformer, d=128
  char_small  raw UTF-8 bytes + 4-layer transformer, d=128, up to 1,024 bytes
  roberta     RoBERTa-base architecture (Wegmann's architecture, 125M) with random weights; RoBERTa BPE
              tokenizer (vocabulary only), up to 512 tokens
Small models: mean-pooled states -> MLP -> 128-d. RoBERTa: mean-pooled 768-d (as adapted Wegmann).

Recipe identical to the graph encoders: matched_blog.pt fit authors; step-addressed sampling of 48 authors x
2 posts (seed 20261117); symmetric InfoNCE tau 0.05; AdamW wd 0.01; 100-step warm-up, linear decay to 5%;
clip 1.0; 2,000 steps; selection by 1,500 fixed internal-dev triplets every 200 steps (patience 6).
Learning rate is the only swept value (per encoder, selected by internal-dev accuracy, never validation).
Evaluation: frozen Blog development protocol (native) and the frozen topic-controlled track.

    CUDA_VISIBLE_DEVICES=0 python scripts/training/train_text_encoder.py --encoder bpe_small --lr 5e-4
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from style_transfer_v1 import console
from style_transfer_v1.fair_protocol import file_digest
from style_transfer_v1.graph_contrastive import blog_triplets, info_nce
from style_transfer_v1.phase_a import dev_map, load_matched, load_protocol, load_validation_graphs, retrieval_rows, summarize

OUT_ROOT = ROOT / "artifacts/style_transfer_v1/encoder_q_v1"
PHASE_B = ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1"


class SmallTransformer(nn.Module):
    def __init__(self, vocab, max_len, d=128, layers=2, heads=4, out=128):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, out), nn.GELU(), nn.Linear(out, out))

    def forward(self, ids, mask):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        x = self.norm(self.enc(x, src_key_padding_mask=~mask))
        m = mask.unsqueeze(-1).float()
        return self.head((x * m).sum(1) / m.sum(1).clamp_min(1))


class RandomRoberta(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import RobertaConfig, RobertaModel
        self.model = RobertaModel(RobertaConfig.from_pretrained("roberta-base"), add_pooling_layer=False)   # config only: random weights
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def forward(self, ids, mask):
        h = self.model(input_ids=ids, attention_mask=mask.long())[0]
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp_min(1)


def build(encoder, train_texts):
    """Returns (model, encode(texts) -> (ids, mask)) for the encoder kind."""
    if encoder == "bpe_small":
        from tokenizers import ByteLevelBPETokenizer
        tok = ByteLevelBPETokenizer()
        tok.train_from_iterator(train_texts, vocab_size=8000, min_frequency=2, special_tokens=["<pad>", "<unk>"])
        max_len = 512
        def encode(texts):
            ids = [e.ids[:max_len] for e in tok.encode_batch(texts)]
            return ids
        return SmallTransformer(tok.get_vocab_size(), max_len, layers=2), encode, max_len, tok.get_vocab_size()
    if encoder == "char_small":
        max_len = 1024
        def encode(texts):
            return [[b + 1 for b in t.encode("utf-8")[:max_len]] for t in texts]       # 0 = padding
        return SmallTransformer(257, max_len, layers=4), encode, max_len, 257
    if encoder == "roberta":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("roberta-base")                              # vocabulary/merges only
        max_len = 512
        def encode(texts):
            return tok(texts, truncation=True, max_length=max_len)["input_ids"]
        return RandomRoberta(), encode, max_len, tok.vocab_size
    raise ValueError(encoder)


def pad(seqs, device, pad_id=0):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, s in enumerate(seqs):
        mask[i, :len(s)] = True
    return ids.to(device), mask.to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=["bpe_small", "char_small", "roberta"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=20261117, help="initialisation + batch order")
    ap.add_argument("--selection-seed", type=int, default=20261117, help="internal-dev selection triplets (kept fixed across seeds)")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--selection", choices=["triplets", "map"], default="triplets",
                    help="checkpoint selection: sampled triplets (original) or leave-one-out MAP over all internal-dev posts")
    ap.add_argument("--forward-batch", type=int, default=16)
    ap.add_argument("--data", help="fairness-format dataset (default: matched_blog.pt; matched_blog_p32.pt for the larger manifest)")
    ap.add_argument("--max-rank", type=int, help="nested cap: keep training posts with rank < N (larger manifest only)")
    ap.add_argument("--batch-authors", type=int, default=48, help="authors per step (48 = matched recipe)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    tag = "" if not args.data else "_" + Path(args.data).stem.replace("matched_blog_", "") + (f"r{args.max_rank}" if args.max_rank else "")
    tag += "" if args.batch_authors == 48 else f"_b{args.batch_authors}"
    tag += "" if args.selection == "triplets" else f"_{args.selection}"      # keeps earlier triplet-selected run names unchanged
    name = f"scratch_{args.encoder}_lr{args.lr:g}{tag}_s{args.seed}"
    out = OUT_ROOT / "runs" / name
    console.banner("from-scratch text encoder (equal priors)", run=name, device=args.device)
    if (out / "results.json").exists():
        console.summary(True, "already complete; refusing to overwrite"); return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    started = time.perf_counter()

    console.section("1. Data and tokenizer")
    data = torch.load(args.data, map_location="cpu", weights_only=False) if args.data else load_matched()
    if args.max_rank is not None:
        data["train"] = {a: [r for r in rows if r["rank"] < args.max_rank] for a, rows in data["train"].items()}
    data["train"] = {a: rows for a, rows in data["train"].items() if len(rows) >= 2}
    val, protocol = load_validation_graphs(), load_protocol()
    authors = sorted(data["train"])
    train_texts = [r["text"] for a in authors for r in data["train"][a]]
    model, encode, max_len, vocab = build(args.encoder, train_texts)
    model = model.to(args.device)
    pad_id = 1 if args.encoder == "roberta" else 0
    params = sum(p.numel() for p in model.parameters())
    console.kv({"fit authors": len(authors), "vocabulary": vocab, "max length": max_len, "parameters": params, "lr": args.lr})

    cache = {}
    def ids_of(texts):
        missing = [t for t in dict.fromkeys(texts) if t not in cache]
        if missing:
            cache.update(zip(missing, encode(missing)))
        return [cache[t] for t in texts]

    def embed(texts):
        outs = []
        for i in range(0, len(texts), args.forward_batch):
            ids, mask = pad(ids_of(texts[i:i + args.forward_batch]), args.device, pad_id)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model(ids, mask).float())
        return torch.cat(outs)

    triplets = blog_triplets(data["dev"], 1500, args.selection_seed)   # fixed selection set across training seeds
    dev_rows = [r for a in sorted(data["dev"]) for r in data["dev"][a]]
    dev_index = {r["post_id"]: i for i, r in enumerate(dev_rows)}

    dev_authors = [a for a in sorted(data["dev"]) for _ in data["dev"][a]]

    @torch.no_grad()
    def dev_score():
        """Returns (selection score, all dev metrics)."""
        model.eval()
        raw = embed([r["text"] for r in dev_rows])
        v = F.normalize(raw, dim=1).cpu()
        m = [float(v[dev_index[a["post_id"]]] @ (v[dev_index[p["post_id"]]] - v[dev_index[n["post_id"]]])) for a, p, n in triplets]
        metrics = {"dev_triplet_acc": sum(1. if x > 0 else .5 if x == 0 else 0. for x in m) / len(m), **{f"dev_{k}": x for k, x in dev_map(raw, dev_authors).items()}}
        model.train()
        return metrics["dev_map" if args.selection == "map" else "dev_triplet_acc"], metrics

    console.section("2. Train")
    from tqdm.auto import tqdm
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    state = {"best": -1., "best_step": 0, "stale": 0, "curve": []}
    model.train()
    bar = tqdm(range(args.max_steps), desc="train", unit="step", mininterval=30)
    for step in bar:
        rng = random.Random(f"{args.seed}:batch:{step}")                 # identical batches to every matched encoder
        chosen = rng.sample(authors, args.batch_authors)
        rows = [r for a in chosen for r in rng.sample(data["train"][a], 2)]
        opt.zero_grad(set_to_none=True)
        values = embed([r["text"] for r in rows])
        a, b = values[::2], values[1::2]
        pos = torch.arange(len(chosen), device=args.device)
        loss = (info_nce(a, b, pos, chosen, chosen, .05) + info_nce(b, a, pos, chosen, chosen, .05)) / 2
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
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
        console.info(f"step {s:5d} loss {float(loss.detach()):.4f} dev {score:.4f}{'  ✔ best' if improved else ''}")
        if improved:
            state.update(best=score, best_step=s)
            torch.save({"model": model.state_dict(), "args": vars(args), "step": s}, out / "best.pt")
        if state["stale"] >= args.patience:
            break
    bar.close()

    console.section("3. Evaluate (best checkpoint)")
    model.load_state_dict(torch.load(out / "best.pt", map_location=args.device, weights_only=False)["model"])
    model.eval()
    ids = sorted(val["texts"])
    with torch.no_grad():
        vec = embed([val["texts"][p] for p in ids]).cpu().numpy()
    rows = retrieval_rows(protocol, dict(zip(ids, vec)))
    track = set(json.loads((PHASE_B / "protocol/topic_track.json").read_text())["episodes"])
    summ, tsumm = summarize(rows), summarize([r for r in rows if f"{r['repeat']}:{r['author']}" in track])
    console.table([{"track": t, **{f"R@1 K{k}": s[str(k)]["r1"]["mean"] for k in (1, 3, 5)}} for t, s in (("native", summ), ("topic-controlled", tsumm))])
    result = {"schema": "q1_scratch_text_v1", "cell": name, "args": vars(args), "parameters": params, "vocabulary": vocab,
              "max_length": max_len, "training": state, "native": summ, "topic_controlled": tsumm, "rows": rows,
              "protocol_sha256": protocol["protocol_sha256"], "seconds": time.perf_counter() - started,
              "code": {"trainer": file_digest(__file__)}, "pretrained_weights_used": False, "official_test_authors_used": 0}
    with (out / "results.json").open("x") as f:
        json.dump(result, f, indent=1)
    console.summary(True, f"{name}: dev {state['best']:.4f}, R@1 K5 native {summ['5']['r1']['mean']:.4f}, topic {tsumm['5']['r1']['mean']:.4f} "
                          f"({console.format_seconds(time.perf_counter() - started)})")


if __name__ == "__main__":
    main()
