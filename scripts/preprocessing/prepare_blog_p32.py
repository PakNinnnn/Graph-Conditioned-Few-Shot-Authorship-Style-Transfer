#!/usr/bin/env python
"""Q2/Q4: larger Blog training manifest (up to 32 posts per fit author), nested over the existing data.

Selection rule = the original matched rule with a larger cap: per fit author, posts of 200-2,000 characters
in corpus order; the first CAP are candidates; posts over 400 parser tokens are dropped (never truncated).
Each kept post records ``rank`` = its position among the eligible posts, so training can use a nested cap
(rank < 8 reproduces the existing matched_blog.pt exactly; verified below, including graph arrays).
Fit authors and the internal-dev set are IDENTICAL to matched_blog.pt (selection stays comparable).
Validation/test posts are never read.

Outputs (written once):
  encoder_q_v1/data/matched_blog_p32.pt       fairness-trainer format (graph = dependency + hierarchy)
  encoder_q_v1/data/lexical_graphs_p32.pt     v2-trainer format (tokens + all edge families; dev/val copied)

    python scripts/preprocessing/prepare_blog_p32.py --workers 48
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/preprocessing"))

import numpy as np
import torch

from style_transfer_v1 import console
from style_transfer_v1.common import load_config, resolve_path
from style_transfer_v1.data import load_posts
from style_transfer_v1.fair_protocol import digest, file_digest, implementation_hashes
from prepare_lexical_graphs import _init, _parse  # noqa: E402  (same graph builder as the existing lexical graphs)

CAP, MAX_TOKENS = 32, 400
Q = ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data"


def dep_hier(rec):
    keep = np.isin(rec["edge_family"], [2, 3])
    return {"x": rec["x"], "node_id": rec["node_id"], "edge_index": rec["edge_index"][:, keep],
            "edge_type": rec["edge_type"][keep], "edge_family": rec["edge_family"][keep]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    out_fair, out_lex = Q / f"matched_blog_p{CAP}.pt", Q / f"lexical_graphs_p{CAP}.pt"
    console.banner(f"Blog manifest, up to {CAP} posts per fit author", fair=console.rel(out_fair), lexical=console.rel(out_lex))
    if out_fair.exists() and out_lex.exists():
        console.summary(True, "already prepared"); return

    console.section("1. Select posts (original rule, larger cap)")
    old = torch.load(ROOT / "artifacts/style_transfer_v1/fairness_v1/matched_blog.pt", map_location="cpu", weights_only=False)
    old_lex = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_phaseB_v1/data/lexical_graphs.pt", map_location="cpu", weights_only=False)
    fit = sorted(old["train"])
    cfg = load_config(str(ROOT / "configs/base.json"))
    data_dir = resolve_path(cfg["data"]["data_dir"])
    posts = load_posts(data_dir, "train", set(fit))
    items = []
    for a in fit:
        eligible = [r for r in posts[a] if 200 <= len(r["text"]) <= 2000][:CAP]
        items += [((a, rank), r) for rank, r in enumerate(eligible)]
    console.kv({"fit authors": len(fit), "candidate posts": len(items)})

    console.section("2. Parse (same builder as the existing lexical graphs)")
    from tqdm.auto import tqdm
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(old_lex["vocabulary"],)) as pool:
        parsed = dict(tqdm(pool.imap(_parse, [(k, r["text"]) for k, r in items], chunksize=32), total=len(items), desc="parse", unit="post"))
    fair, lex, dropped = {}, {}, 0
    for (a, rank), r in items:
        rec = parsed[(a, rank)]
        if len(rec["tokens"]) > MAX_TOKENS:
            dropped += 1; continue
        fair.setdefault(a, []).append({"post_id": r["post_id"], "text": r["text"], "text_sha256": r["text_sha256"], "rank": rank, "graph": dep_hier(rec)})
        lex.setdefault(a, []).append({**rec, "post_id": r["post_id"], "rank": rank})
    n = sum(len(v) for v in fair.values())
    console.kv({f"dropped (> {MAX_TOKENS} tokens)": dropped, "kept posts": n,
                "kept with rank < 8 / 16 / 32": " / ".join(str(sum(r['rank'] < c for v in fair.values() for r in v)) for c in (8, 16, 32))})

    console.section("3. Verify the rank < 8 subset reproduces matched_blog.pt exactly")
    mismatched = 0
    for a in fit:
        new8 = [r for r in fair.get(a, []) if r["rank"] < 8]
        ref = old["train"][a]
        same = len(new8) == len(ref) and all(
            x["post_id"] == y["post_id"] and all(np.array_equal(x["graph"][k], y["graph"][k]) for k in y["graph"]) for x, y in zip(new8, ref))
        mismatched += not same
    console.check("nested 8-post subset identical (ids and graph arrays)", mismatched == 0, f"{len(fit) - mismatched}/{len(fit)} authors")
    if mismatched:
        raise SystemExit("nested subset differs from matched_blog.pt; refusing to write")

    console.section("4. Save")
    prov = dict(old["provenance"])
    prov.update({"variant": f"p{CAP}: up to {CAP} posts per fit author (original rule, larger cap); internal dev identical to matched_blog.pt",
                 "parent_dataset_sha256": old["provenance"]["dataset_sha256"], "preparation_script_sha256": file_digest(__file__),
                 "implementation": implementation_hashes(),
                 "post_hashes": {"train": {a: [r["text_sha256"] for r in fair[a]] for a in fit},
                                 "dev": old["provenance"]["post_hashes"]["dev"]}})
    prov.pop("dataset_sha256")
    prov["dataset_sha256"] = digest(prov)
    Q.mkdir(parents=True, exist_ok=True)
    torch.save({"train": fair, "dev": old["dev"], "provenance": prov, "reference": old["reference"]}, out_fair)
    torch.save({"schema": f"phaseB_lexical_graphs_p{CAP}_v1", "protocol_sha256": old_lex["protocol_sha256"], "vocabulary": old_lex["vocabulary"],
                "train": lex, "dev": old_lex["dev"], "val": old_lex["val"]}, out_lex)
    console.output(console.rel(out_fair), "fairness format"); console.output(console.rel(out_lex), "lexical format")
    console.summary(True, f"{n:,} training posts ({n / sum(len(v) for v in old['train'].values()):.2f}× the matched data)")


if __name__ == "__main__":
    main()
