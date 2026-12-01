#!/usr/bin/env python
"""Score benchmark predictions with the STYLL metrics and auxiliary metrics.

Per (K, source author, target author) direction, exactly as STYLL /
``run_authorship_eval.py``: LUAR set embeddings of the 16 source texts, the
target author's 16 evaluation texts and the 16 outputs give AWAY/TOWARDS;
SIM = mean MIS(source_i, output_i) rescaled by mean MIS(source_i, target_i);
JOINT = sqrt(sqrt(AWAY*TOWARDS)*SIM); system scores average directions.
Auxiliary: Wegmann style similarity, CoLA acceptability, GPT-2 perplexity,
copy rate, reference-copy rate, distinct-n, latency, memory.
CIs: target-author-clustered bootstrap; ``--compare`` gives paired deltas.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from style_transfer_v1 import console
from style_transfer_v1.common import progress, ARTIFACT_ROOT, load_config, read_jsonl, resolve_device, resolve_path, write_json
from style_transfer_v1.metrics import LUAREmbedder, MISScorer, clustered_bootstrap, copy_rate, distinct_n, safe_mean, styll_pair_scores
from style_transfer_v1.quality import longest_common_ngram

METRICS = ("joint", "away", "towards", "sim")


def score_file(path, manifest, luar, mis, extras, seed, samples):
    rows = read_jsonl(path)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["k"], row["source_author"], row["target_author"])].append(row)
    source_cache, target_cache, pairs = {}, {}, []
    for (k, source, target), items in progress(sorted(groups.items()), desc=f"score {Path(path).stem}", unit="direction"):
        items.sort(key=lambda r: r["source_index"])
        sources = [r["source_text"] for r in items]
        outputs = [r["output"][0] for r in items]
        targets = manifest["target_authors"][target]["evaluation_texts"][: len(sources)]
        if source not in source_cache:
            source_cache[source] = luar.embed_set(manifest["source_authors"][source]["texts"])
        if target not in target_cache:
            target_cache[target] = luar.embed_set(manifest["target_authors"][target]["evaluation_texts"])
        sim_value = safe_mean(mis.score(sources, outputs))
        sim_min = safe_mean(mis.score(sources[: len(targets)], targets))
        scores = styll_pair_scores(source_embedding=source_cache[source], target_embedding=target_cache[target], transferred_embedding=luar.embed_set(outputs), sim_value=sim_value, sim_min_value=sim_min)
        reference_copy = [max(longest_common_ngram(o, ref) for ref in r["reference_texts"]) >= 8 for o, r in zip(outputs, items)]
        pairs.append({"k": k, "source_author": source, "target_author": target, **scores, "copy_rate": copy_rate(outputs, sources), "reference_copy_rate": float(np.mean(reference_copy)), "n": len(items)})
    task_metrics = extras(rows) if extras else {}
    summary = {}
    for k in sorted({p["k"] for p in pairs}) + ["all"]:
        selected = [p for p in pairs if k == "all" or p["k"] == k]
        summary[str(k)] = {metric: clustered_bootstrap(selected, lambda rs, m=metric: float(np.mean([r[m] for r in rs])), cluster_key="target_author", samples=samples, seed=seed) for metric in (*METRICS, "copy_rate", "reference_copy_rate")}
        outputs = [r["output"][0] for r in rows if k == "all" or r["k"] == k]
        summary[str(k)]["distinct_1"], summary[str(k)]["distinct_2"] = distinct_n(outputs, 1), distinct_n(outputs, 2)
        for name, values in task_metrics.items():
            summary[str(k)][name] = safe_mean([v for v, r in zip(values, rows) if k == "all" or r["k"] == k])
    return pairs, summary


def paired_delta(left_pairs, right_pairs, seed, samples):
    right = {(p["k"], p["source_author"], p["target_author"]): p for p in right_pairs}
    joined = [{"k": p["k"], "target_author": p["target_author"], **{m: p[m] - right[key][m] for m in METRICS}} for p in left_pairs if (key := (p["k"], p["source_author"], p["target_author"])) in right]
    if len(joined) != len(left_pairs):
        raise SystemExit("paired comparison requires identical benchmark directions")
    return {str(k): {m: clustered_bootstrap([r for r in joined if k == "all" or r["k"] == k], lambda rs, m=m: float(np.mean([r[m] for r in rs])), cluster_key="target_author", samples=samples, seed=seed) for m in METRICS} for k in sorted({r["k"] for r in joined}) + ["all"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/base.json"))
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--predictions", nargs="+", required=True, help="prediction names (without .jsonl)")
    parser.add_argument("--compare", nargs=2, action="append", metavar=("LEFT", "RIGHT"), help="paired delta LEFT - RIGHT")
    parser.add_argument("--skip-fluency", action="store_true")
    parser.add_argument("--output-name", help="scores.<name>.json (default: joined prediction names; set it when many systems would overflow the filename limit)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()
    config = load_config(args.config)
    bench_dir = ARTIFACT_ROOT / "benchmarks" / args.benchmark
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    device = resolve_device(args.device)
    evaluators = config["evaluators"]
    console.banner(f"Benchmark scoring: {args.benchmark}", track=manifest["track"], systems=", ".join(args.predictions), device=device,
                   style_evaluator="LUAR (set-level, 32-token inputs)", meaning_evaluator="Mutual Implication Score", fluency="skipped" if args.skip_fluency else "CoLA acceptability + GPT-2-large perplexity")
    console.section("Load evaluators")
    luar = LUAREmbedder(str(resolve_path(evaluators["luar_checkpoint"])), evaluators["luar_tokenizer"], device=device)
    mis = MISScorer(device)
    extras = None
    if not args.skip_fluency:
        from style_transfer_v1.metrics import AcceptabilityScorer, MeanPooledEmbedder, PerplexityScorer
        cola = AcceptabilityScorer(evaluators["acceptability_model"], evaluators["acceptability_label"], device=device)
        ppl = PerplexityScorer(evaluators["perplexity_model"], device=device)
        style = MeanPooledEmbedder(evaluators["style_model"], device=device)
        profile = {author: style.embed_set(data["evaluation_texts"]) for author, data in manifest["target_authors"].items()}

        def extras(rows):
            outputs = [r["output"][0] for r in rows]
            vectors = style.embed_texts(outputs)
            return {"acceptability": cola.score(outputs), "perplexity": ppl.score(outputs),
                    "wegmann_target_similarity": [float(np.dot(v, profile[r["target_author"]]) / (np.linalg.norm(v) * np.linalg.norm(profile[r["target_author"]]) + 1e-12)) for v, r in zip(vectors, rows)]}
    out_dir = bench_dir / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    console.section("Score systems")
    all_pairs, report = {}, {"benchmark": args.benchmark, "track": manifest["track"], "systems": {}}
    for name in args.predictions:
        path = bench_dir / "predictions" / f"{name}.jsonl"
        pairs, summary = score_file(path, manifest, luar, mis, extras, config["seed"], args.bootstrap_samples)
        all_pairs[name] = pairs
        meta = json.loads(path.with_suffix(".manifest.json").read_text())
        summary["latency_seconds_per_task"] = meta.get("seconds_per_task")
        summary["peak_gpu_memory_bytes"] = meta.get("latency", {}).get("peak_gpu_memory_bytes")
        report["systems"][name] = summary
        with (out_dir / f"{name}.per_pair.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
            writer.writeheader(); writer.writerows(pairs)

    for left, right in args.compare or []:
        report.setdefault("paired", {})[f"{left} - {right}"] = paired_delta(all_pairs[left], all_pairs[right], config["seed"], args.bootstrap_samples)
    path = out_dir / f"scores.{args.output_name or '+'.join(args.predictions)}.json"
    write_json(path, report)
    console.section("Results (mean over source→target directions, 95% author-clustered CI)")
    for name, summary in report["systems"].items():
        console.info(f"{name}")
        console.table([{"K": k, "JOINT": s["joint"], "AWAY": s["away"]["estimate"], "TOWARDS": s["towards"]["estimate"], "SIM": s["sim"]["estimate"],
                        "copy": s["copy_rate"]["estimate"], "ref-copy": s["reference_copy_rate"]["estimate"], **({"CoLA": s["acceptability"], "PPL": s["perplexity"]} if "acceptability" in s else {})}
                       for k, s in summary.items() if isinstance(s, dict) and "joint" in s], indent=4)
        console.kv({"seconds per task": summary["latency_seconds_per_task"], "peak GPU memory": console.format_bytes(summary["peak_gpu_memory_bytes"])}, indent=4)
    for comparison, deltas in report.get("paired", {}).items():
        console.section(f"Paired difference: {comparison}")
        console.table([{"K": k, **{m.upper(): v[m] for m in ("joint", "away", "towards", "sim")}} for k, v in deltas.items()])
    console.output(console.rel(path), "scores")
    console.summary(None, "scoring finished")


if __name__ == "__main__":
    main()
