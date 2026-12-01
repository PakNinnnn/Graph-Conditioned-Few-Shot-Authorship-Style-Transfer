#!/usr/bin/env python
"""Stage 2 PAN long-passage metrics (complements score_benchmark.py, which gives the STYLL AWAY/TOWARDS/SIM/JOINT on the
same 16 segments per direction).

Each (K, source author, target author) direction rewrites one ~700-token passage (16 consecutive story segments). The 16
outputs are re-assembled in source order and scored as ONE passage:
  name_recall      character names kept: capitalised tokens that are not sentence-initial in the source passage (minus a
                   stop-list), share present in the output passage. Fan fiction meaning hinges on who does what.
  quote_parity     1 - |#quoted spans(out) - #quoted spans(src)| / max(#src, 1), floored at 0: dialogue structure kept.
  passage_ppl_ratio  GPT-2-large perplexity of the output passage / of the source passage (cross-segment fluency and
                   coherence; < 1 is not "better", values far above 1 flag broken passages).
  passage_ppl      GPT-2-large perplexity of the output passage.
CIs: target-author-clustered bootstrap (as score_benchmark.py); --compare LEFT RIGHT gives paired deltas.

    CUDA_VISIBLE_DEVICES=0 python scripts/evaluation/score_pan_long.py --benchmark pan_dev_long_v1 --predictions <names>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from style_transfer_v1 import console
from style_transfer_v1.common import ARTIFACT_ROOT, load_config, progress, read_jsonl, resolve_device, write_json
from style_transfer_v1.metrics import PerplexityScorer, clustered_bootstrap

METRICS = ("name_recall", "quote_parity", "passage_ppl_ratio", "passage_ppl")
QUOTE = re.compile(r'["“”]([^"“”]{1,400})["“”]')
TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
STOP = {"I", "I'm", "I'd", "I've", "I'll", "Mr", "Mrs", "Ms", "Dr", "OK", "Okay", "Oh", "Yes", "No", "God", "TV"}


def names(passage: str) -> set[str]:
    """Capitalised word tokens that are not sentence-initial (a cheap, model-free character-name proxy)."""
    out = set()
    for sent in re.split(r'(?<=[.!?])\s+|\n+', passage):
        toks = TOKEN.findall(sent)
        out.update(t for t in toks[1:] if t[0].isupper() and t not in STOP and not t.isupper())
    return out


def passage_metrics(src: str, out: str) -> dict:
    n_src = names(src)
    q_src, q_out = len(QUOTE.findall(src)), len(QUOTE.findall(out))
    out_tokens = set(TOKEN.findall(out))
    return {"name_recall": (len(n_src & out_tokens) / len(n_src)) if n_src else float("nan"),
            "quote_parity": max(0.0, 1 - abs(q_out - q_src) / max(q_src, 1))}


def directions(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["k"], r["source_author"], r["target_author"])].append(r)
    out = []
    for (k, s, t), items in sorted(groups.items()):
        items.sort(key=lambda r: r["source_index"])
        out.append({"k": k, "source_author": s, "target_author": t, "source": " ".join(r["source_text"] for r in items),
                    "output": " ".join(r["output"][0] for r in items), "n": len(items)})
    return out


def summarise(pairs, seed, samples):
    summary = {}
    for k in sorted({p["k"] for p in pairs}) + ["all"]:
        sel = [p for p in pairs if k == "all" or p["k"] == k]
        summary[str(k)] = {m: clustered_bootstrap(sel, lambda rs, m=m: float(np.nanmean([r[m] for r in rs])), samples=samples, seed=seed)
                           for m in METRICS}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/pan_s2_base.json"))
    ap.add_argument("--benchmark", default="pan_dev_long_v1")
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--compare", nargs=2, action="append", metavar=("LEFT", "RIGHT"))
    ap.add_argument("--output-name")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bootstrap-samples", type=int, default=2000)
    args = ap.parse_args()
    config = load_config(args.config)
    bench = ARTIFACT_ROOT / "benchmarks" / args.benchmark
    device = resolve_device(args.device)
    console.banner(f"PAN long-passage scoring: {args.benchmark}", systems=", ".join(args.predictions), device=device,
                   unit="one re-assembled 16-segment passage per (K, source, target) direction")
    console.section("1. Fluency model")
    ppl = PerplexityScorer(config["evaluators"]["perplexity_model"], device=device)
    src_ppl = {}
    report, per = {"benchmark": args.benchmark, "systems": {}}, {}
    console.section("2. Score systems")
    for name in args.predictions:
        pairs = directions(read_jsonl(bench / "predictions" / f"{name}.jsonl"))
        todo = [p["source"] for p in pairs if p["source"] not in src_ppl]
        src_ppl.update(zip(todo, ppl.score(todo)) if todo else [])
        out_ppl = ppl.score([p["output"] for p in pairs])
        for p, o in zip(progress(pairs, desc=name, unit="passage", leave=False), out_ppl):
            p.update(passage_metrics(p["source"], p["output"]), passage_ppl=o, passage_ppl_ratio=o / src_ppl[p["source"]])
        per[name] = pairs
        report["systems"][name] = summarise(pairs, config["seed"], args.bootstrap_samples)
    for left, right in args.compare or []:
        r = {(p["k"], p["source_author"], p["target_author"]): p for p in per[right]}
        joined = [{"k": p["k"], "target_author": p["target_author"], **{m: p[m] - r[(p["k"], p["source_author"], p["target_author"])][m] for m in METRICS}}
                  for p in per[left]]
        report.setdefault("paired", {})[f"{left} - {right}"] = summarise(joined, config["seed"], args.bootstrap_samples)
    out = bench / "scores" / f"long.{args.output_name or '+'.join(args.predictions)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    console.section("3. Results (mean over directions; 95% target-clustered CI)")
    fmt = lambda d: f"{d['estimate']:.3f} [{d['ci_low']:.3f}, {d['ci_high']:.3f}]"
    for name, s in report["systems"].items():
        console.info(name)
        console.table([{"K": k, **{m: fmt(v[m]) for m in METRICS}} for k, v in s.items()], indent=4)
    for comp, s in report.get("paired", {}).items():
        console.section(f"Paired difference: {comp}")
        console.table([{"K": k, **{m: fmt(v[m]) for m in METRICS}} for k, v in s.items()])
    console.output(console.rel(out), "long-passage scores")
    console.summary(None, "scoring finished")


if __name__ == "__main__":
    main()
