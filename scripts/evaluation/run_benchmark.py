#!/usr/bin/env python
"""Generate benchmark predictions for one rewriter.

Systems: style_prefix = a trained rewriter (--checkpoint); copy = the source unchanged (sanity lower bound).
--input-mode neutralized rewrites PEGASUS paraphrases of the source. --guidance-scale 2 --rerank 5 is the guided best-of-five
protocol of the report (candidates are selected with the Wegmann style encoder and MIS, never with LUAR).
Writes artifacts/style_transfer_v1/benchmarks/<benchmark>/predictions/<name>.jsonl and <name>.manifest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm.auto import tqdm

from style_transfer_v1 import console
from style_transfer_v1.common import ARTIFACT_ROOT, cached_file_hash, environment_manifest, load_config, read_jsonl, resolve_device, resolve_path, resolve_precision, write_json, write_jsonl
from style_transfer_v1.data import expand_benchmark_tasks
from style_transfer_v1.inference import GenerationConfig, TransferSystem, apply_style_control
from style_transfer_v1.metrics import scaled_away_towards, scaled_sim, joint


def rerank(tasks, candidates, manifest, track, style_model, mis):
    """Best of N: maximise single-text JOINT (style emb + MIS)."""
    chosen = []
    for task, options in zip(tasks, candidates):
        if len(options) == 1:
            chosen.append(options[0]); continue
        target = manifest["target_authors"][task["target_author"]]
        source_vector = style_model.embed_texts([task["source_text"]])[0]
        if track == "A":  # published: pair with the i-th target text
            target_text = target["evaluation_texts"][task["source_index"] % len(target["evaluation_texts"])]
            target_vector = style_model.embed_texts([target_text])[0]
        else:             # Blog: only the conditioning references may be used
            target_text = task["reference_texts"][0]
            target_vector = style_model.embed_set(task["reference_texts"])
        sim_min = mis.score([task["source_text"]], [target_text])[0]
        sims = mis.score([task["source_text"]] * len(options), options)
        vectors = style_model.embed_texts(options)
        scores = [joint(*scaled_away_towards(v, source_vector, target_vector), scaled_sim(s, sim_min)) for v, s in zip(vectors, sims)]
        chosen.append(options[int(np.argmax(scores))])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/base.json"))
    parser.add_argument("--benchmark", required=True, help="name under artifacts/style_transfer_v1/benchmarks")
    parser.add_argument("--system", choices=["style_prefix", "copy"], required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--encoder-checkpoint", help="override style encoder checkpoint")
    parser.add_argument("--encoder-type", choices=["relational_v2", "pan_story"])
    parser.add_argument("--input-mode", choices=["raw", "neutralized"], default="raw")
    parser.add_argument("--control", choices=["correct", "zero", "random", "swapped"], default="correct")
    parser.add_argument("--k", type=int, nargs="+")
    parser.add_argument("--rerank", type=int, default=0)
    parser.add_argument("--guidance-scale", type=float, default=1.0, help="style-guided decoding vs the mean training style (1 = plain decoding)")
    parser.add_argument("--name", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--final-test", action="store_true", help="required for the sealed test benchmark")
    parser.add_argument("--limit-tasks", type=int, help="first N tasks only (smoke tests; do not score such predictions against full runs)")
    args = parser.parse_args()
    config = load_config(args.config)
    bench_dir = ARTIFACT_ROOT / "benchmarks" / args.benchmark
    manifest = json.loads((bench_dir / "manifest.json").read_text())
    if manifest.get("sealed") and not args.final_test:
        raise SystemExit("sealed test benchmark: pass --final-test only for the single final evaluation")
    out = bench_dir / "predictions" / f"{args.name}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --name")
    tasks = expand_benchmark_tasks(manifest, args.k)[: args.limit_tasks]
    device = resolve_device(args.device)
    console.banner(f"Benchmark generation: {args.name}", benchmark=f"{args.benchmark} (track {manifest['track']}, {manifest['split']})", system=args.system,
                   checkpoint=console.rel(args.checkpoint) if args.checkpoint else "—", input_mode=args.input_mode, style_control=args.control,
                   rerank=f"best of {args.rerank}" if args.rerank > 1 else "off", tasks=f"{len(tasks)} (K={sorted({t['k'] for t in tasks})})", device=device)
    dtype = resolve_precision(config["training"]["precision"], device)
    generation = GenerationConfig(**config["generation"])
    candidates_per_task = max(args.rerank, 1)
    # ---- inputs
    if args.input_mode == "neutralized":
        neutral = {row["source_id"]: row["neutralized_candidates"] for row in read_jsonl(bench_dir / "sources.neutralized.jsonl")}
        inputs = [neutral[f"{t['source_author']}#{t['source_index']}"][:candidates_per_task] for t in tasks]
        if any(len(x) < candidates_per_task for x in inputs):
            raise SystemExit("not enough paraphrases; rerun paraphrase.py with --num-return-sequences >= --rerank")
    else:
        if args.guidance_scale != 1.0:   # guided decoding returns one sequence per input: repeat the source instead
            inputs = [[t["source_text"]] * candidates_per_task for t in tasks]
        else:
            inputs = [[t["source_text"]] for t in tasks]
            generation.num_return_sequences = candidates_per_task
    # ---- system
    provenance = {"system": args.system, "input_mode": args.input_mode, "control": args.control, "rerank": args.rerank, "generation": asdict(generation)}
    if args.system == "copy":
        candidates = [[t["source_text"]] for t in tasks]
        stats = {"seconds": 0.0}
    else:
        spec = dict(config["encoder"])
        if args.encoder_checkpoint:
            spec["checkpoint"] = args.encoder_checkpoint
        if args.encoder_type:
            spec["type"] = args.encoder_type
        system = TransferSystem.from_checkpoint(resolve_path(args.checkpoint), encoder_spec=spec, device=device, dtype=dtype, embedding_cache_path=resolve_path(config["embedding_cache"]))
        provenance["encoder"] = spec
        provenance.update(checkpoint=args.checkpoint, checkpoint_sha256=cached_file_hash(resolve_path(args.checkpoint)))
        if args.guidance_scale != 1.0:
            # Style guidance against the "average author": mean style vector of the training pairs (never benchmark authors).
            from style_transfer_v1.encoders import EmbeddingCache, attach_style_keys, spec_fingerprint
            train_vectors = attach_style_keys(read_jsonl(resolve_path(config["training_data"]["train"])), spec_fingerprint(spec), EmbeddingCache(resolve_path(config["embedding_cache"])))
            reference, reference_name = torch.from_numpy(np.stack(list(train_vectors.values())).astype(np.float32).mean(0)).to(device), "mean training style"
            system.guidance = {"scale": args.guidance_scale, "reference": reference}
            provenance["guidance"] = {"scale": args.guidance_scale, "reference": reference_name}
        styles = system.style_vectors([t["reference_texts"] for t in tasks])
        styles = apply_style_control(styles, [t["target_author"] for t in tasks], args.control, config["seed"], [t["k"] for t in tasks])
        flat_inputs = [x for options in inputs for x in options]
        flat_styles = np.repeat(styles, [len(o) for o in inputs], axis=0) if styles is not None else None
        outputs, stats = system.generate(flat_inputs, flat_styles, generation)
        candidates, cursor = [], 0
        for options in inputs:
            candidates.append([text for row in outputs[cursor:cursor + len(options)] for text in row])
            cursor += len(options)
    selected = [c[0] for c in candidates]
    if args.rerank > 1:
        from style_transfer_v1.metrics import MeanPooledEmbedder, MISScorer
        selected = rerank(tasks, candidates, manifest, manifest["track"], MeanPooledEmbedder(config["evaluators"]["style_model"], device=device), MISScorer(device))
    rows = [{**t, "inputs": i, "candidates": c, "output": [s], "system_name": args.name} for t, i, c, s in zip(tasks, inputs, candidates, selected)]
    write_jsonl(out, rows)
    write_json(out.with_suffix(".manifest.json"), {**provenance, "benchmark": args.benchmark, "tasks": len(tasks), "latency": stats, "seconds_per_task": stats["seconds"] / max(len(tasks), 1), "environment": environment_manifest(device)})
    console.section("Result")
    console.kv({"tasks": len(rows), "generation time": console.format_seconds(stats["seconds"]), "seconds per task": stats["seconds"] / max(len(rows), 1),
                "peak GPU memory": console.format_bytes(stats.get("peak_gpu_memory_bytes"))})
    console.output(console.rel(out), "predictions")
    console.summary(None, f"{args.name} generated")


if __name__ == "__main__":
    main()
