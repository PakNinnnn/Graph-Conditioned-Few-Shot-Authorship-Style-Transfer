#!/usr/bin/env python
"""Filter neutralized pairs and export a manual-audit sample.

Every candidate in ``neutralized_candidates`` is checked.  The kept paraphrase
is the passing candidate with the highest semantic score (first passing one if
no scorer); if none passes, the row is rejected with the reasons of its best
candidate.  The chosen text replaces ``neutralized_text``.

Outputs (next to ``--output-prefix``): ``.pairs.jsonl`` (accepted),
``.rejected.jsonl`` (with reasons), ``.audit.csv`` (stratified sample with
blank annotation columns) and ``.audit_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console
from style_transfer_v1.common import progress, guard_output_path, load_config, read_jsonl, resolve_device, stable_seed, write_json, write_jsonl
from style_transfer_v1.quality import QualityConfig, check_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True, help="neutralized JSONL")
    parser.add_argument("--output-prefix", required=True, help="e.g. …/stage1_data/dev_v1/train")
    parser.add_argument("--original-key", default="target_text")
    parser.add_argument("--semantic", choices=["none", "mis", "simcse"], default="mis", help="meaning scorer (threshold: pair_quality.min_semantic_score)")
    parser.add_argument("--audit-size", type=int, default=200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ner", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    quality = QualityConfig(**config["pair_quality"])
    prefix = guard_output_path(args.output_prefix)
    rows = list({row.get("episode_id", i): row for i, row in enumerate(read_jsonl(args.input))}.values())
    console.banner("Pair quality audit", input=console.rel(args.input), output_prefix=console.rel(prefix), rows=len(rows), semantic_scorer=args.semantic, named_entity_check=not args.no_ner)
    console.plan(4 if args.semantic != "none" else 3)
    console.section("Scoring")
    nlp = None
    if not args.no_ner and (quality.min_entity_recall is not None or quality.min_named_entity_recall is not None):
        import spacy
        from functools import lru_cache
        # Cache parses: every candidate of a row re-checks the same original.
        nlp = lru_cache(maxsize=16)(spacy.load("en_core_web_sm", disable=["lemmatizer"]))
    if args.semantic == "none" and quality.min_semantic_score is not None:
        console.warn(f"min_semantic_score={quality.min_semantic_score} is ignored because --semantic none")
    candidates = [row.get("neutralized_candidates") or [row["neutralized_text"]] for row in rows]
    originals = [row[args.original_key] for row in rows]
    flat_original = [o for o, options in zip(originals, candidates) for _ in options]
    flat_candidate = [c for options in candidates for c in options]
    flat_semantic = [None] * len(flat_candidate)
    if args.semantic != "none":
        from style_transfer_v1.metrics import MISScorer, SimCSEScorer
        device = resolve_device(args.device)
        scorer = MISScorer(device) if args.semantic == "mis" else SimCSEScorer(device)
        console.info(f"scoring {len(flat_candidate)} candidates ({len(flat_candidate) / max(len(rows), 1):.1f} per pair) with {args.semantic}")
        flat_semantic = scorer.score(flat_original, flat_candidate)
    accepted, rejected, reasons, chosen_index = [], [], Counter(), Counter()
    rule_results = []  # per row: [(non-semantic rejection reasons, semantic score) per candidate]
    cursor = 0
    for row, original, options in progress(list(zip(rows, originals, candidates)), desc="audit pairs", unit="pair"):
        flags_all = row.get("neutralizer_flags") or [{}] * len(options)
        checked = []
        for j, text in enumerate(options):
            flags = flags_all[j] if j < len(flags_all) else {}
            found, scores = check_pair(original, text, quality, nlp=nlp, hit_max_length=bool(flags.get("hit_max_length")), semantic_score=flat_semantic[cursor + j])
            if flags.get("input_truncated"):
                found.append("input_truncated")
            checked.append((j, text, found, scores))
        cursor += len(options)
        rule_results.append([([r for r in c[2] if r != "semantic_drift"], c[3].get("semantic_score")) for c in checked])
        rank = lambda item: (not item[2], item[3].get("semantic_score") or 0.0, -item[0])  # passing first, then meaning
        j, text, found, scores = max(checked, key=rank)
        row = {**row, "neutralized_text": text, "selected_candidate": j, "candidates_passing": sum(1 for c in checked if not c[2]),
               "quality_scores": scores, "rejection_reasons": found}
        (rejected if found else accepted).append(row)
        reasons.update(found or ["accepted"])
        if not found:
            chosen_index[j] += 1
    write_jsonl(Path(str(prefix) + ".pairs.jsonl"), accepted)
    write_jsonl(Path(str(prefix) + ".rejected.jsonl"), rejected)

    # Stratified manual audit: half accepted, half spread over rejection reasons.
    rng = random.Random(stable_seed(config["seed"], "audit", str(prefix)))
    by_reason = defaultdict(list)
    for row in rejected:
        by_reason[row["rejection_reasons"][0]].append(row)
    sample = rng.sample(accepted, min(len(accepted), args.audit_size // 2))
    per_reason = max(1, (args.audit_size - len(sample)) // max(len(by_reason), 1))
    for reason in sorted(by_reason):
        sample += rng.sample(by_reason[reason], min(per_reason, len(by_reason[reason])))
    with open(str(prefix) + ".audit.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode_id", "author_id", "status", "reasons", "original", "neutralized", "length_ratio", "copy_ratio", "semantic_score", "meaning_preserved(1-5)", "style_neutralized(1-5)", "entities/negation/numbers_ok(y/n)", "notes"])
        for row in sample:
            scores = row["quality_scores"]
            writer.writerow([row.get("episode_id"), row.get("author_id"), "rejected" if row["rejection_reasons"] else "accepted", ";".join(row["rejection_reasons"]), row[args.original_key], row["neutralized_text"], round(scores.get("length_ratio", 0), 3), round(scores.get("copy_ratio", 0), 3), scores.get("semantic_score"), "", "", "", ""])
    summary = {"input": args.input, "rows": len(rows), "accepted": len(accepted), "rejected": len(rejected), "acceptance_rate": len(accepted) / max(len(rows), 1), "reason_counts": dict(reasons.most_common()), "authors_accepted": len({r.get("author_id") for r in accepted}), "quality_config": config["pair_quality"], "semantic": args.semantic, "audit_rows": len(sample)}
    accepted_semantic = [r["quality_scores"]["semantic_score"] for r in accepted if r["quality_scores"].get("semantic_score") is not None]
    if accepted_semantic:
        import numpy as np
        values = np.array(accepted_semantic)
        summary["accepted_semantic"] = {"median": float(np.median(values)), "q25": float(np.percentile(values, 25)), "q75": float(np.percentile(values, 75))}
    # Acceptance at other semantic thresholds, from the per-candidate results above.
    if args.semantic != "none":
        summary["acceptance_at_semantic_threshold"] = {
            str(t): sum(any(not rules and score is not None and score >= t for rules, score in row_checks) for row_checks in rule_results) / max(len(rows), 1)
            for t in (0.5, 0.6, 0.7, 0.8)}
    summary["selected_candidate_counts"] = {str(k): v for k, v in sorted(chosen_index.items())}
    write_json(Path(str(prefix) + ".audit_summary.json"), summary)
    console.section("Result")
    console.kv({"accepted": f"{len(accepted)} / {len(rows)} ({100 * summary['acceptance_rate']:.1f}%)", "authors with accepted pairs": summary["authors_accepted"],
                "candidates per pair": max((len(c) for c in candidates), default=1), "semantic threshold": quality.min_semantic_score if args.semantic != "none" else "off"})
    if "accepted_semantic" in summary:
        a = summary["accepted_semantic"]
        console.kv({f"{args.semantic} of accepted (median [q25, q75])": f"{a['median']:.3f} [{a['q25']:.3f}, {a['q75']:.3f}]"})
    if "acceptance_at_semantic_threshold" in summary:
        console.section("Acceptance if the semantic threshold were …")
        console.table([{"threshold": t, "accepted": f"{100 * v:.1f}%", "pairs": round(v * len(rows))} for t, v in summary["acceptance_at_semantic_threshold"].items()])
    console.section("Rejection reasons (a pair can have several)")
    console.table([{"reason": reason, "count": count, "share": f"{100 * count / max(len(rows), 1):.1f}%"} for reason, count in reasons.most_common()])
    for suffix, what in ((".pairs.jsonl", "accepted pairs"), (".rejected.jsonl", "rejected pairs"), (".audit.csv", f"manual audit sample ({len(sample)} rows)"), (".audit_summary.json", "summary")):
        console.output(console.rel(str(prefix) + suffix), what)
    console.summary(None, f"{100 * summary['acceptance_rate']:.1f}% of pairs accepted")


if __name__ == "__main__":
    main()
