#!/usr/bin/env python
"""Train a style-prefix T5 run (Stage I reconstruction or Stage II distillation).

The run directory is ``<output_root>/runs/<run_name>``; ``--resume`` continues
from ``checkpoints/last.pt``.  ``init_from`` (Stage II) loads a Stage I
``best.pt`` without modifying it.  ``init_components`` copies only selected
weight groups (``lora``, ``projector``) from another run, e.g. to freeze a
task-adapted LoRA decoder and train a new style projector (staged alignment).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from style_transfer_v1 import console
from style_transfer_v1.common import config_hash, environment_manifest, guard_output_path, load_config, read_jsonl, resolve_device, resolve_path, resolve_precision, seed_everything, stable_seed, write_json
from style_transfer_v1.encoders import EmbeddingCache, attach_style_keys, spec_fingerprint
from style_transfer_v1.model import StyleModelConfig, build_model, load_checkpoint, load_components
from style_transfer_v1.training import TrainConfig, Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, help="override (smoke tests)")
    parser.add_argument("--limit-train", type=int, help="use the first N training pairs (smoke tests)")
    parser.add_argument("--run-name", help="override run_name")
    parser.add_argument("--seed", type=int, help="override training.seed (seed replicas); run name gets a _s<seed> suffix unless --run-name is given")
    parser.add_argument('--distributed', action='store_true', help='torchrun: one run with synchronized gradients and unchanged global batch')
    args = parser.parse_args()
    primary = True
    if args.distributed:
        import torch.distributed as dist
        if 'LOCAL_RANK' not in os.environ:
            parser.error('--distributed must be launched with python -m torch.distributed.run')
        local_rank = int(os.environ['LOCAL_RANK'])
        if args.device != 'cpu':
            torch.cuda.set_device(local_rank)
            args.device = f'cuda:{local_rank}'
        dist.init_process_group(backend='gloo' if args.device == 'cpu' else 'nccl')
        primary = dist.get_rank() == 0
    config = load_config(args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    run_name = args.run_name or (f"{config['run_name']}_s{args.seed}" if args.seed is not None else config["run_name"])
    out_dir = guard_output_path(Path(config["output_root"]) / "runs" / run_name)
    if (out_dir / "checkpoints/last.pt").exists() and not args.resume:
        raise SystemExit(f"{out_dir} already has a run; pass --resume or choose another --run-name")
    device = resolve_device(args.device)
    train_config = TrainConfig.from_dict(config["training"])
    if args.max_steps:
        train_config.max_steps = args.max_steps
    dtype = resolve_precision(train_config.precision, device)
    initialization_run_name = config.get('initialization_run_name', run_name)
    initialization_seed = stable_seed(train_config.seed, 'process', initialization_run_name)
    seed_everything(initialization_seed)
    console.banner(f"Train {run_name}", config=args.config, run_dir=console.rel(out_dir), device=f"{device} ({dtype})", mode="resume" if args.resume else "fresh run")
    console.plan(4)
    console.section("Data and style embeddings")

    model_config = StyleModelConfig.from_dict(config["model"])
    train_rows = read_jsonl(resolve_path(config["training_data"]["train"]))[: args.limit_train]
    val_rows = read_jsonl(resolve_path(config["training_data"]["validation"]))
    if {row.get("split") for row in train_rows} & {"test"} or {row.get("split") for row in val_rows} & {"test"}:
        raise SystemExit("official test data must not be used for training or selection")
    embeddings, fingerprint = {}, None
    if model_config.uses_style:
        fingerprint = spec_fingerprint(config["encoder"])
        cache = EmbeddingCache(resolve_path(config["embedding_cache"]))
        embeddings = attach_style_keys(train_rows + val_rows, fingerprint, cache)
        dims = {vector.shape[0] for vector in embeddings.values()}
        if dims != {model_config.style_dim}:
            raise SystemExit(f"style_dim {model_config.style_dim} != cached embedding dims {dims}")

    console.kv({"train pairs": len(train_rows), "validation pairs": len(val_rows), "train authors": len({r.get("author_id") or r.get("target_author") for r in train_rows}),
                "input → output keys": f"{train_config.input_key} → {train_config.output_key}",
                "style encoder": f"{config['encoder'].get('name', config['encoder']['type'])} ({fingerprint})" if fingerprint else "none (no-style model)",
                "cached embeddings": len(embeddings)})
    console.section("Model")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_config.base_model, revision=model_config.base_revision)
    if config.get("init_from"):
        model, payload = load_checkpoint(resolve_path(config["init_from"]), device="cpu", override={"trainable": model_config.trainable, "gradient_checkpointing": model_config.gradient_checkpointing})
        if model.config.prefix_length != model_config.prefix_length or model.config.lora.rank != model_config.lora.rank:
            raise SystemExit("init_from architecture differs from this config")
        init_info = {"init_from": config["init_from"], "init_step": payload.get("step"), "init_val_metrics": payload.get("val_metrics")}
    else:
        model, init_info = build_model(model_config), {}
    if config.get("init_components"):
        if config.get("init_from"):
            raise SystemExit("use either init_from or init_components, not both")
        spec = config["init_components"]
        init_info = load_components(model, resolve_path(spec["checkpoint"]), spec["components"])
        init_info["init_from"] = f"{spec['checkpoint']} [{', '.join(spec['components'])}]"
    report = model.parameter_report()
    lora = report["lora_report"]
    console.kv({"base model": model_config.base_model, "backbone weights": model_config.backbone_init or "pretrained base", "trainable": model_config.trainable,
                "style injection": model_config.injection.type if model_config.uses_style else "none (no-style model)",
                "style tokens": f"{model_config.style_token_count} ({'encoder prefix' if model_config.injection.type == 'prefix' else 'decoder memory, layers ' + model_config.injection.layers})",
                "projector": f"{model_config.projector.type}, style norm {model_config.projector.style_normalization}",
                "LoRA": f"r={lora['rank']} alpha={lora['alpha']} dropout={lora['dropout']} {lora['placement']} → {lora['wrapped_modules']} modules {lora['module_groups']}" if lora else "none",
                "init from": init_info.get("init_from", "pretrained base"),
                "parameters total / trainable": f"{report['total']:,} / {report['trainable']:,} ({100 * report['trainable_fraction']:.3f}%)",
                "  projector / injection / LoRA": f"{report['projector']:,} / {report['style_adapter']:,} / {report['lora']:,} (LoRA trainable {report['lora_trainable']:,})"})
    metadata = {"run_name": run_name, "config_hash": config_hash(config), "encoder_fingerprint": fingerprint, "encoder": config["encoder"], **init_info}
    metadata.update(initialization_run_name=initialization_run_name, initialization_seed=initialization_seed)
    if args.distributed:
        metadata['distributed'] = {'method': 'synchronous_microbatch_gradient_sum', 'world_size': dist.get_world_size(),
                                   'global_batch_size': train_config.batch_size * train_config.accumulation_steps,
                                   'nccl_p2p_disable': os.environ.get('NCCL_P2P_DISABLE')}
    if primary:
        write_json(out_dir / "run_manifest.json", {**metadata, "config": config, "parameter_report": report, "precision": str(dtype), "train_rows": len(train_rows), "validation_rows": len(val_rows), "train_authors": len({r.get("author_id") or r.get("target_author") for r in train_rows}),
                                               "tokenizer": {"name": model_config.base_model, "revision": model_config.base_revision, "max_input_tokens": train_config.max_input_tokens, "max_output_tokens": train_config.max_output_tokens},
                                               "environment": environment_manifest(device, [resolve_path(config["training_data"]["train"]), resolve_path(config["training_data"]["validation"])])})
    trainer_type = Trainer
    if args.distributed:
        from style_transfer_v1.distributed_training import DistributedTrainer
        trainer_type = DistributedTrainer
    trainer = trainer_type(model, tokenizer, train_rows, val_rows, embeddings, train_config, out_dir, device, dtype, metadata)
    console.section("Training")
    console.kv({"batch × accumulation": f"{train_config.batch_size} × {train_config.accumulation_steps} = {train_config.batch_size * train_config.accumulation_steps}",
                "learning rates": f"projector {train_config.lr_projector:g}, injection {train_config.lr_style_adapter or train_config.lr_projector:g}, LoRA {train_config.lr_lora:g}, full {train_config.lr_full:g}",
                "schedule": f"{train_config.warmup_steps} warm-up steps, then {train_config.schedule}",
                "max steps / eval every / patience": f"{train_config.max_steps} / {train_config.eval_every} / {train_config.patience}",
                "max tokens in / out": f"{train_config.max_input_tokens} / {train_config.max_output_tokens}",
                "Adam beta2 (style pathway)": train_config.adam_beta2_style or 0.999,
                "counterfactual loss": (f"on: weight {train_config.counterfactual.weight}, margin {train_config.counterfactual.margin}, "
                                        f"contrast {'without' if train_config.counterfactual.dropout_free else 'with'} dropout") if train_config.counterfactual.enabled else "off"})
    if args.resume:
        trainer.resume()
    summary = trainer.train()
    console.section("Result")
    history = summary["history"][-1] if summary["history"] else {}
    console.kv({"best val loss": summary["best_val_loss"], "best step": summary["best_step"], "steps run": summary["steps"],
                "stopped because": "early stopping" if trainer.state["stale"] >= train_config.patience else "max steps/epochs",
                "last style gap (swapped − correct)": history.get("style_gap_swapped_minus_correct", "n/a"),
                "peak GPU memory": console.format_bytes(summary.get("peak_gpu_memory_bytes"))})
    console.output(console.rel(out_dir / "checkpoints/best.pt"), "best checkpoint")
    console.output(console.rel(out_dir / "logs/train_log.jsonl"), "step log")
    console.summary(None, f"{run_name} finished")
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
