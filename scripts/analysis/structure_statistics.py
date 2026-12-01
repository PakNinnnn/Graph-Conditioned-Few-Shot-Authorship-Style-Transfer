#!/usr/bin/env python
"""Phase A3: is there author signal in dependency structure beyond node statistics?

Per post, three count channels are extracted from the same graphs the encoders use:
  node  delexicalised token labels (FUNC:/PUNCT:/POS:) + sentence-length buckets
  edge  head-label | relation | dependent-label for every dependency arc
  path  two-arc upward chains  dependent | rel | head | rel | grandparent
and a CONTROL edge channel (``edgeperm``) in which dependent labels are shuffled across the post's arcs:
the head, relation and dependent-label multisets are identical; only who-attaches-to-whom is destroyed.

Two read-outs on the frozen development retrieval protocol (811 authors, 100 candidates, K = 1/3/5):
  1. training-free: sqrt(freq) x IDF per channel, channels L2-normalised and concatenated, cosine;
  2. learned: a small MLP trained with the matched-encoder recipe (48 authors x 2 posts per step,
     symmetric InfoNCE tau 0.05, 2,000 steps, best step by fixed internal-dev triplets), several seeds.
Vocabularies, IDF and standardisation are fitted on training-fit authors only.

    python scripts/analysis/structure_statistics.py --device cuda:0 --seeds 1 2 3
"""
from __future__ import annotations

import argparse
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
from style_transfer_v1.phase_a import (PHASE, fit_vocabulary, idf_weights, load_matched, load_protocol, load_validation_graphs,
                                       paired, retrieval_rows, save_json, structure_counts, summarize, vectorize)

FEATURE_SETS = {
    "node": ["node"],
    "edge": ["edge"],
    "path": ["path"],
    "edgeperm": ["edgeperm"],
    "node+edge": ["node", "edge"],
    "node+edgeperm": ["node", "edgeperm"],
    "node+edge+path": ["node", "edge", "path"],
}
CHANNELS = ("node", "edge", "path", "edgeperm")


def counts_for(records, node_labels, edge_labels, desc):
    from tqdm.auto import tqdm
    out = {c: [] for c in CHANNELS}
    for rec in tqdm(records, desc=desc, unit="post", leave=False):
        real = structure_counts(rec, node_labels, edge_labels)
        perm = structure_counts(rec, node_labels, edge_labels, permute_dependents=True, seed="phaseA3")
        for c in ("node", "edge", "path"):
            out[c].append(real[c])
        out["edgeperm"].append(perm["edge"])
    return out


class CountMLP(nn.Module):
    def __init__(self, dim, hidden=256, out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


def train_mlp(train_x, train_authors, dev_x, dev_triplets, *, seed, device, steps=2000, batch_authors=48, eval_every=200, patience=6):
    """Matched-encoder recipe on count vectors. Returns the best-dev-step model (eval mode)."""
    torch.manual_seed(seed); rng = random.Random(seed)
    model = CountMLP(train_x.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    by_author = {}
    for i, a in enumerate(train_authors):
        by_author.setdefault(a, []).append(i)
    authors = sorted(a for a, v in by_author.items() if len(v) >= 2)
    X = torch.from_numpy(train_x).to(device); D = torch.from_numpy(dev_x).to(device)
    best, best_state, stale, history = -1.0, None, 0, []
    for step in range(1, steps + 1):
        model.train()
        chosen = rng.sample(authors, batch_authors)
        pairs = [rng.sample(by_author[a], 2) for a in chosen]
        z = F.normalize(model(X[[i for p in pairs for i in p]]), dim=1).view(batch_authors, 2, -1)
        logits = z[:, 0] @ z[:, 1].T / 0.05
        target = torch.arange(batch_authors, device=device)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                e = F.normalize(model(D), dim=1)
                a, p, n = (torch.tensor(c, device=device) for c in zip(*dev_triplets))
                acc = float(((e[a] * e[p]).sum(1) > (e[a] * e[n]).sum(1)).float().mean())
            history.append({"step": step, "loss": float(loss), "dev_triplet_acc": acc})
            if acc > best:
                best, stale = acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state); model.eval()
    return model, best, history


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--min-posts", type=int, default=5, help="vocabulary: keep features seen in >= this many training posts")
    args = ap.parse_args()
    out = PHASE / "results/A3_structure_statistics.json"
    console.banner("author signal in structural statistics", output=console.rel(out), device=args.device, seeds=args.seeds)
    if out.exists():
        console.summary(True, "result exists; refusing to overwrite"); return
    started = time.perf_counter()

    console.section("1. Data")
    matched, val, protocol = load_matched(), load_validation_graphs(), load_protocol()
    voc = val["vocabulary"]; node_labels, edge_labels = voc["node_labels"], voc["edge_labels"]
    train_authors = [a for a, rows in matched["train"].items() for _ in rows]
    train_records = [r["graph"] for rows in matched["train"].values() for r in rows]
    dev_authors = [a for a, rows in matched["dev"].items() for _ in rows]
    dev_records = [r["graph"] for rows in matched["dev"].values() for r in rows]
    val_ids = sorted(val["graphs"]); val_records = [val["graphs"][p] for p in val_ids]
    console.kv({"train-fit authors / posts": f"{len(matched['train']):,} / {len(train_records):,}",
                "internal-dev authors / posts": f"{len(matched['dev']):,} / {len(dev_records):,}",
                "validation posts (protocol)": f"{len(val_records):,}"})

    console.section("2. Count channels")
    tc = counts_for(train_records, node_labels, edge_labels, "train counts")
    dc = counts_for(dev_records, node_labels, edge_labels, "dev counts")
    vc = counts_for(val_records, node_labels, edge_labels, "validation counts")
    vocabs = {c: fit_vocabulary(tc[c], args.min_posts) for c in CHANNELS}
    mats = {split: {c: vectorize(cs[c], vocabs[c]) for c in CHANNELS} for split, cs in (("train", tc), ("dev", dc), ("val", vc))}
    idf = {c: idf_weights(mats["train"][c]) for c in CHANNELS}
    console.table([{"channel": c, "vocabulary": len(vocabs[c]), "mean distinct per val post": float((mats["val"][c] > 0).sum(1).mean()),
                    "val mass covered": float(mats["val"][c].sum(1).mean())} for c in CHANNELS])

    def featurize(split, channels, weighted):
        parts = []
        for c in channels:
            m = np.sqrt(mats[split][c]) * (idf[c] if weighted else 1.0)
            parts.append(m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12))
        return np.concatenate(parts, axis=1).astype(np.float32)

    console.section("3. Training-free retrieval (sqrt-freq x IDF, cosine)")
    free = {}
    for name, channels in FEATURE_SETS.items():
        x = featurize("val", channels, True)
        free[name] = retrieval_rows(protocol, dict(zip(val_ids, x)))
    free_summary = {n: summarize(r) for n, r in free.items()}
    console.table([{"features": n, **{f"R@1 K{k}": s[str(k)]["r1"]["mean"] for k in (1, 3, 5)}, "R@5 K5": s["5"]["r5"]["mean"]}
                   for n, s in free_summary.items()])
    comparisons = [("node+edge", "node"), ("node+edge", "node+edgeperm"), ("edge", "edgeperm"), ("node+edge+path", "node+edge")]
    free_pairs = {f"{a} - {b}": {f"K{k}": paired(free[a], free[b], k) for k in (1, 5)} for a, b in comparisons}
    console.table([{"comparison": c, **{f"Δ R@1 {k}": f"{v[k]['mean']*100:+.2f} [{v[k]['ci95'][0]*100:+.2f},{v[k]['ci95'][1]*100:+.2f}]" for k in v}}
                   for c, v in free_pairs.items()])

    console.section("4. Learned MLP (matched recipe)")
    rng = random.Random(20261117)
    dev_by = {}
    for i, a in enumerate(dev_authors):
        dev_by.setdefault(a, []).append(i)
    dev_list = sorted(dev_by)
    triplets = []
    for _ in range(1500):
        a = rng.choice(dev_list); b = rng.choice([x for x in dev_list if x != a])
        p, q = rng.sample(dev_by[a], 2); triplets.append((p, q, rng.choice(dev_by[b])))
    learned, learned_meta = {}, {}
    for name, channels in FEATURE_SETS.items():
        tx, dx, vx = (featurize(s, channels, False) for s in ("train", "dev", "val"))
        mu, sd = tx.mean(0), tx.std(0) + 1e-4                     # standardisation fitted on training-fit posts only
        tx, dx, vx = ((m - mu) / sd for m in (tx, dx, vx))
        for seed in args.seeds:
            model, best, hist = train_mlp(tx, train_authors, dx, triplets, seed=seed, device=args.device)
            with torch.no_grad():
                emb = model(torch.from_numpy(vx).to(args.device)).float().cpu().numpy()
            learned[f"{name}/s{seed}"] = retrieval_rows(protocol, dict(zip(val_ids, emb)))
            learned_meta[f"{name}/s{seed}"] = {"input_dim": int(tx.shape[1]), "best_dev_triplet_acc": best, "history": hist}
            r = summarize(learned[f"{name}/s{seed}"])
            console.info(f"{name:16s} seed {seed}  dev {best:.4f}  R@1 K1/K3/K5 "
                         f"{r['1']['r1']['mean']:.4f} / {r['3']['r1']['mean']:.4f} / {r['5']['r1']['mean']:.4f}")
    learned_summary = {n: summarize(r) for n, r in learned.items()}

    def seed_mean(name, k):
        return float(np.mean([learned_summary[f"{name}/s{s}"][str(k)]["r1"]["mean"] for s in args.seeds]))
    console.table([{"features": n, **{f"R@1 K{k} (seed mean)": seed_mean(n, k) for k in (1, 3, 5)},
                    "K5 seed range": f"{min(learned_summary[f'{n}/s{s}']['5']['r1']['mean'] for s in args.seeds):.4f}–"
                                     f"{max(learned_summary[f'{n}/s{s}']['5']['r1']['mean'] for s in args.seeds):.4f}"}
                   for n in FEATURE_SETS])
    learned_pairs = {f"{a} - {b} / s{s}": {f"K{k}": paired(learned[f"{a}/s{s}"], learned[f"{b}/s{s}"], k) for k in (1, 5)}
                     for a, b in comparisons for s in args.seeds}
    console.table([{"comparison": c, **{f"Δ R@1 {k}": f"{v[k]['mean']*100:+.2f} [{v[k]['ci95'][0]*100:+.2f},{v[k]['ci95'][1]*100:+.2f}]" for k in v}}
                   for c, v in learned_pairs.items()])

    console.section("5. Save")
    save_json(out, {"schema": "phaseA3_structure_statistics_v1", "protocol_sha256": protocol["protocol_sha256"],
                    "min_posts": args.min_posts, "seeds": args.seeds, "vocab_sizes": {c: len(v) for c, v in vocabs.items()},
                    "training_free": {"summary": free_summary, "paired": free_pairs},
                    "learned": {"summary": learned_summary, "paired": learned_pairs, "meta": learned_meta},
                    "seconds": time.perf_counter() - started, "official_test_authors_used": 0})
    console.output(console.rel(out), "results")
    console.summary(True, f"A3 done in {console.format_seconds(time.perf_counter() - started)}")


if __name__ == "__main__":
    main()
