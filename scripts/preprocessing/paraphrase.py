#!/usr/bin/env python
"""Resumable PEGASUS neutralization of any JSONL file.

Rows are processed in file order in fixed batches; batch ``i`` always uses
seed ``stable_seed(neutralizer.seed, fingerprint, i)``, so a resumed run
regenerates exactly what an uninterrupted run would.  Each output row keeps
the input fields and adds ``neutralized_text`` (first candidate; the audit
step later picks the best passing candidate),
``neutralized_candidates`` and full provenance.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tqdm.auto import tqdm

from style_transfer_v1 import console
from style_transfer_v1.common import append_jsonl, environment_manifest, guard_output_path, iter_jsonl, load_config, read_jsonl, resolve_device, write_json
from style_transfer_v1.neutralizer import NeutralizerConfig, PegasusNeutralizer, batch_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--id-key", default="episode_id")
    parser.add_argument("--text-key", default="target_text")
    parser.add_argument("--num-return-sequences", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--granularity", choices=["segment", "sentence"], help="override neutralizer.granularity")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = dict(config["neutralizer"])
    if args.num_return_sequences:
        settings["num_return_sequences"] = args.num_return_sequences
    if args.batch_size:
        settings["batch_size"] = args.batch_size
    if args.granularity:
        settings["granularity"] = args.granularity
    neutralizer_config = NeutralizerConfig(**settings)
    output = guard_output_path(args.output)
    rows = read_jsonl(args.input)[: args.limit]
    done = {row[args.id_key] for row in iter_jsonl(output) if row.get("neutralizer_fingerprint") == neutralizer_config.fingerprint()}
    device = resolve_device(args.device)
    console.banner("PEGASUS neutralization", input=console.rel(args.input), output=console.rel(output), device=device,
                   rows=len(rows), already_done=len(done & {row[args.id_key] for row in rows}),
                   decoding=f"{'sampling' if neutralizer_config.do_sample else 'beam'} top_p={neutralizer_config.top_p} T={neutralizer_config.temperature} x{neutralizer_config.num_return_sequences} candidates",
                   granularity=neutralizer_config.granularity + (" (paraphrase each sentence, re-join)" if neutralizer_config.granularity == "sentence" else " (whole input, as TinyStyler)"),
                   fingerprint=neutralizer_config.fingerprint())
    console.section("Model")
    neutralizer = PegasusNeutralizer(neutralizer_config, device)
    write_json(output.with_suffix(".manifest.json"), {"neutralizer": asdict(neutralizer_config), "fingerprint": neutralizer_config.fingerprint(), "limits": neutralizer.limits(), "input": args.input, "rows": len(rows), "environment": environment_manifest(device, [args.input])})
    console.kv(neutralizer.limits())
    console.section("Generation (resumable: finished batches are skipped)")
    size = neutralizer_config.batch_size
    batches = [rows[i:i + size] for i in range(0, len(rows), size)]
    skipped_batches = 0
    for index, batch in enumerate(tqdm(batches, desc="neutralize", unit="batch")):
        if all(row[args.id_key] in done for row in batch):
            skipped_batches += 1
            continue
        seed = batch_seed(neutralizer_config, index)
        results = neutralizer.paraphrase_batch([row[args.text_key] for row in batch], seed)
        records = []
        for row, candidates in zip(batch, results):
            records.append({**row, "neutralized_text": candidates[0]["text"], "neutralized_candidates": [c["text"] for c in candidates], "neutralizer_flags": candidates,
                            "neutralizer_fingerprint": neutralizer_config.fingerprint(), "neutralizer_model": neutralizer_config.model_name, "neutralizer_revision": neutralizer_config.revision,
                            "generation_seed": seed, "batch_index": index, "input_token_length": neutralizer.token_length(row[args.text_key])})
        append_jsonl(output, records)
    console.kv({"batches total": len(batches), "skipped (already done)": skipped_batches, "generated now": len(batches) - skipped_batches})
    console.output(console.rel(output))
    console.section("Spot check (first 2 rows)")
    for row in list(iter_jsonl(output))[:2]:
        console.text_block("original", row[args.text_key])
        console.text_block("paraphrase", row["neutralized_text"])
        console.info("")
    console.summary(None, "neutralization finished")


if __name__ == "__main__":
    main()
