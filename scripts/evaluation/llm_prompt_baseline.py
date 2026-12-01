#!/usr/bin/env python
"""LLM-prompt baseline ("just a prompt") for few-shot authorship style transfer.

For every benchmark task (source text + K reference posts of the target author)
an instruction-tuned LLM is asked to rewrite the source in the target author's
style. The task set is copied from an existing prediction file, so the LLM sees
exactly the same sources and the same K reference posts as our model. Calls go to any
OpenAI-compatible endpoint (--base-url).

Outputs (benchmark format, scored by score_benchmark.py):
    predictions/<name>.jsonl  +  predictions/<name>.manifest.json
Raw responses are cached per task in predictions/<name>.responses.jsonl, so a
re-run only calls the API for tasks that are still missing (resumable).

Example:
    export OPENAI_API_KEY=...
    python scripts/evaluation/llm_prompt_baseline.py \
        --benchmark blog_dev_pilot_20261113 --model gpt-4o --name llm_gpt4o --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from style_transfer_v1 import console  # noqa: E402
from style_transfer_v1.common import ARTIFACT_ROOT, read_jsonl  # noqa: E402

PROMPT_VERSION = "v1"

# Prompt: explicit about which stylistic properties to copy, about keeping the
# content, and about not borrowing content from the examples (the same
# constraints our model is evaluated against).
SYSTEM_PROMPT = (
    "You are an expert writer who can imitate any person's writing style. "
    "You rewrite texts so they read as if a specific author wrote them, while keeping the original meaning."
)
USER_TEMPLATE = """Below are {n_examples} example text(s) written by one author.

{examples}

Rewrite the following text so that it reads as if this author had written it.
- Imitate the author's writing style: word choice, spelling, capitalization, punctuation, sentence length and structure, formality, tone, slang, and any other habits or quirks visible in the examples.
- Preserve the meaning and content of the original text: do not add, remove, or change any information.
- Do not copy topics, names, or sentences from the examples; only their style.
- Keep roughly the same length as the original text.

Text to rewrite:
<text>
{source}
</text>

Return only a JSON object of the form {{"rewrite": "<rewritten text>"}}, with no other text."""


def build_prompt(row: dict) -> str:
    examples = "\n\n".join(f"<example {i}>\n{t.strip()}\n</example {i}>" for i, t in enumerate(row["reference_texts"], 1))
    return USER_TEMPLATE.format(n_examples=len(row["reference_texts"]), examples=examples, source=row["source_text"].strip())


def parse_rewrite(raw: str) -> str:
    """Extract the rewrite from a JSON reply (tolerates code fences / surrounding text)."""
    cleaned = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    cleaned = fenced.group(1) if fenced else cleaned
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    payload = json.loads(match.group(0) if match else cleaned)
    rewrite = str(payload["rewrite"]).strip()
    if not rewrite:
        raise ValueError("empty rewrite")
    return rewrite


def call_llm(client, args, prompt: str) -> tuple[str, str, dict]:
    kwargs = dict(model=args.model, messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
    if args.temperature is not None:  # some reasoning models (o-series) reject temperature
        kwargs["temperature"] = args.temperature
    resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    meta = {"resolved_model": getattr(resp, "model", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None), "completion_tokens": getattr(usage, "completion_tokens", None)}
    return parse_rewrite(raw), raw, meta


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default="blog_dev_pilot_20261113")
    ap.add_argument("--tasks-from", default="blog_graph_g2_r5", help="prediction file whose task set (sources + references) is reused")
    ap.add_argument("--name", required=True, help="prediction name, e.g. llm_gpt4o")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"), help="OpenAI-compatible base URL ending in /v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--temperature", type=float, default=0.0, help="use a negative value to omit the parameter")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5], help="subset of K values to run")
    ap.add_argument("--limit", type=int, help="only the first N tasks (smoke test)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent API requests")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--retry-sleep", type=float, default=5.0)
    ap.add_argument("--allow-missing", action="store_true",
                    help="write predictions from cached responses only (no API calls); unanswered tasks are dropped and listed in the manifest")
    ap.add_argument("--dry-run", action="store_true", help="print one prompt and the task counts, no API calls")
    args = ap.parse_args()
    if args.temperature is not None and args.temperature < 0:
        args.temperature = None
    return args


def main() -> None:
    args = parse_args()
    pred_dir = ARTIFACT_ROOT / "benchmarks" / args.benchmark / "predictions"
    tasks = [r for r in read_jsonl(pred_dir / f"{args.tasks_from}.jsonl") if r["k"] in args.k]
    tasks.sort(key=lambda r: r["task_id"])
    if args.limit:
        tasks = tasks[: args.limit]
    cache_path = pred_dir / f"{args.name}.responses.jsonl"
    done = {}
    if cache_path.exists():
        for r in read_jsonl(cache_path):
            done[r["task_id"]] = r
    todo = [r for r in tasks if r["task_id"] not in done]

    console.banner("LLM-prompt style-transfer baseline", benchmark=args.benchmark, model=args.model, name=args.name)
    console.section("1. Tasks")
    console.kv({"task source": f"{args.tasks_from}.jsonl", "K values": args.k, "tasks": len(tasks),
                "cached responses": len(tasks) - len(todo), "to request": len(todo), "prompt version": PROMPT_VERSION,
                "temperature": "omitted" if args.temperature is None else args.temperature, "base URL": args.base_url})

    if args.dry_run:
        console.section("Example prompt (first task)")
        print(f"[system]\n{SYSTEM_PROMPT}\n\n[user]\n{build_prompt(tasks[0])}")
        console.summary(True, "dry run only, no API calls")
        return

    if todo and not args.allow_missing:
        key = os.environ.get(args.api_key_env)
        if not key:
            sys.exit(f"✘ missing API key env var {args.api_key_env}")
        from openai import OpenAI
        from tqdm.auto import tqdm
        client = OpenAI(api_key=key, base_url=args.base_url, max_retries=0, timeout=120)
        lock, failures = threading.Lock(), []

        def work(row):
            prompt = build_prompt(row)
            for attempt in range(1, args.retries + 1):
                try:
                    started = time.time()
                    rewrite, raw, meta = call_llm(client, args, prompt)
                    return {"task_id": row["task_id"], "rewrite": rewrite, "raw": raw, "seconds": time.time() - started,
                            "prompt_sha256": hashlib.sha256((SYSTEM_PROMPT + prompt).encode()).hexdigest(), **meta}
                except Exception as error:  # network / rate limit / unparsable reply -> retry
                    last = f"{type(error).__name__}: {error}"
                    time.sleep(args.retry_sleep * attempt)
            return {"task_id": row["task_id"], "error": last}

        console.section("2. Query the LLM")
        with cache_path.open("a") as stream, ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(work, row) for row in todo]
            for future in tqdm(as_completed(futures), total=len(futures), desc="requests", unit="task"):
                result = future.result()
                with lock:
                    if "error" in result:
                        failures.append(result)
                        continue
                    done[result["task_id"]] = result
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n"); stream.flush()
        console.check("all requests answered", not failures, f"{len(failures)} failed" if failures else "")
        for f in failures[:5]:
            console.warn(f"{f['task_id']}: {f['error'][:200]}")
        if failures:
            console.summary(False, f"{len(failures)} tasks failed; re-run the same command to retry them")
            sys.exit(1)

    # ---- write the benchmark prediction file (only when every task is answered)
    console.section("3. Write predictions")
    rows, seconds, tokens = [], [], [0, 0]
    missing = [t["task_id"] for t in tasks if t["task_id"] not in done]
    for task in tasks:
        if task["task_id"] not in done:
            continue
        r = done[task["task_id"]]
        rows.append({**{k: task[k] for k in ("task_id", "k", "source_author", "target_author", "source_index", "source_text", "reference_texts", "reference_ids")},
                     "inputs": [task["source_text"]], "candidates": [r["rewrite"]], "output": [r["rewrite"]], "system_name": args.name})
        seconds.append(r.get("seconds", 0.0))
        tokens[0] += r.get("prompt_tokens") or 0; tokens[1] += r.get("completion_tokens") or 0
    out = pred_dir / f"{args.name}.jsonl"
    with out.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    copied = sum(r["output"][0].strip() == r["source_text"].strip() for r in rows)
    models = sorted({str(done[t["task_id"]].get("resolved_model")) for t in tasks if t["task_id"] in done})
    manifest = {"benchmark": args.benchmark, "system": "llm_prompt", "model": args.model, "resolved_models": models,
                "base_url": args.base_url, "temperature": args.temperature, "prompt_version": PROMPT_VERSION,
                "system_prompt": SYSTEM_PROMPT, "user_template": USER_TEMPLATE, "tasks_from": args.tasks_from,
                "tasks": len(rows), "missing_task_ids": missing, "seconds_per_task": sum(seconds) / max(len(seconds), 1),
                "latency": {"peak_gpu_memory_bytes": None}, "usage_tokens": {"prompt": tokens[0], "completion": tokens[1]},
                "input_mode": "raw", "rerank": 1, "control": "correct", "argv": sys.argv}
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    console.kv({"predictions": len(rows), "missing tasks (dropped)": len(missing), "unchanged copies of the source": copied, "resolved model(s)": ", ".join(models),
                "prompt / completion tokens": f"{tokens[0]:,} / {tokens[1]:,}"})
    console.output(console.rel(out), "predictions")
    console.summary(True, f"{args.name}: {len(rows)} predictions written")


if __name__ == "__main__":
    main()
