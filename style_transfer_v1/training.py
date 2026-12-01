"""Shared Stage I / Stage II trainer for :class:`StylePrefixT5`.

Objective (TinyStyler): token-level cross-entropy ``-log p(y | x, s)`` with
teacher forcing; padding labels are ``-100``.  TinyStyler selects the
checkpoint with the lowest validation loss; we do the same and add early
stopping, resume, and a *style-usage probe* at every evaluation: validation
loss with the correct style vs. in-batch swapped and zero styles.  A
near-zero gap means the decoder is ignoring the style prefix.

The optional counterfactual hinge objective is OFF by default and is not part
of TinyStyler's formulation.
"""

from __future__ import annotations

import json
import math
import random
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from . import console
from .common import progress, append_jsonl, rng_state, restore_rng_state, stable_seed, write_json
from .model import StylePrefixT5, is_style_parameter, save_checkpoint


@dataclass
class CounterfactualConfig:
    enabled: bool = False
    weight: float = 0.1
    margin: float = 0.5
    # Compute the correct/swapped contrast without dropout.  With dropout on, the two
    # passes use independent masks and the per-example NLL difference has noise std
    # ~0.15 nats/token (Exp 1 audit), ~50x the style effect: the hinge then optimises noise.
    dropout_free: bool = False


@dataclass
class TrainConfig:
    lr_projector: float = 1e-3
    lr_lora: float = 3e-4
    lr_full: float = 1e-5
    lr_style_adapter: float | None = None   # decoder injection modules; default lr_projector
    weight_decay: float = 0.0
    # Adam beta2 for the style pathway (projector + injection modules).  Default 0.999
    # remembers the ~1e4x larger gradients of the first few hundred steps for thousands
    # of steps, shrinking the projector's effective step 66-180x (Exp 1 audit).
    adam_beta2_style: float | None = None
    batch_size: int = 16
    accumulation_steps: int = 4
    warmup_steps: int = 200
    schedule: str = "constant"   # "constant" | "linear" | "cosine" after warmup
    max_steps: int = 20000
    max_epochs: int = 50
    eval_every: int = 250
    patience: int = 8
    min_delta: float = 1e-4
    max_grad_norm: float = 1.0
    max_input_tokens: int = 80
    max_output_tokens: int = 80
    input_key: str = "neutralized_text"
    output_key: str = "target_text"
    style_key: str = "style_key"
    precision: str = "auto"
    seed: int = 20261104
    log_every: int = 25
    max_val_examples: int = 2000
    eval_batch_size: int = 32
    counterfactual: CounterfactualConfig = field(default_factory=CounterfactualConfig)

    @classmethod
    def from_dict(cls, value: dict) -> "TrainConfig":
        value = dict(value)
        counterfactual = CounterfactualConfig(**value.pop("counterfactual", {}))
        return cls(counterfactual=counterfactual, **value)


class Collator:
    def __init__(self, tokenizer, embeddings: dict[str, np.ndarray], config: TrainConfig, style_dim: int):
        self.tokenizer, self.embeddings, self.config, self.style_dim = tokenizer, embeddings, config, style_dim

    def __call__(self, rows: list[dict]) -> dict:
        inputs = self.tokenizer([row[self.config.input_key] for row in rows], max_length=self.config.max_input_tokens, truncation=True, padding=True, return_tensors="pt")
        labels = self.tokenizer([row[self.config.output_key] for row in rows], max_length=self.config.max_output_tokens, truncation=True, padding=True, return_tensors="pt")["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100
        if self.style_dim:
            style = torch.from_numpy(np.stack([self.embeddings[row[self.config.style_key]] for row in rows])).float()
        else:
            style = None
        return {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"], "labels": labels, "style": style, "authors": [row.get("author_id") or row.get("target_author") for row in rows]}


@contextmanager
def dropout_disabled(model: nn.Module):
    """Deterministic forward passes that still build a graph (train() restored after)."""
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


def counterfactual_hinge(correct_nll: torch.Tensor, swapped_nll: torch.Tensor, margin: float) -> torch.Tensor:
    """Per-example hinge: zero once the swapped-style NLL exceeds the correct one by ``margin``."""
    return torch.relu(margin + correct_nll - swapped_nll)


def derangement_roll(authors: list) -> torch.Tensor | None:
    """Index permutation pairing each row with a different-author row."""
    n = len(authors)
    for shift in range(1, n):
        index = [(i + shift) % n for i in range(n)]
        if all(authors[i] != authors[j] for i, j in enumerate(index)):
            return torch.tensor(index)
    return None


def format_train_record(record: dict, max_steps: int) -> str:
    """One aligned line per logged optimizer step."""
    rates = "/".join(f"{rate:.1e}" for rate in record["lr"])
    memory = f" │ mem {record['peak_gpu_memory_bytes'] / 1e9:5.1f} GB" if "peak_gpu_memory_bytes" in record else ""
    hinge = f" │ cf {record['counterfactual_hinge']:.3f}" if "counterfactual_hinge" in record else ""
    return (f"  step {record['step']:>6}/{max_steps} │ ep {record['epoch']:>3} │ loss {record['loss']:.4f} │ lr {rates}"
            f" │ |grad| proj {record['grad_norm_projector']:.3f} lora {record['grad_norm_lora']:.3f}"
            + (f" adapter {record['grad_norm_style_adapter']:.3f}" if "grad_norm_style_adapter" in record else "")
            + (f" gate {record['mean_gate']:+.3f}" if "mean_gate" in record else "") +
            f" │ {record['examples_per_second']:6.1f} ex/s{memory}{hinge}")


def format_eval_record(record: dict, improved: bool, patience: int) -> str:
    """Evaluation line incl. the style-usage probe (swapped/zero style losses)."""
    parts = [f"  ── eval @ step {record['step']:>6} │ val {record['val_loss']:.4f}"]
    if "val_loss_zero_style" in record:
        parts.append(f"zero-style {record['val_loss_zero_style']:.4f}")
    if "style_gap_swapped_minus_correct" in record:
        parts.append(f"swapped-style {record['val_loss_swapped_style']:.4f} (gap {record['style_gap_swapped_minus_correct']:+.4f})")
    parts.append("✔ new best, saved best.pt" if improved else f"no improvement ({record['stale']}/{patience})")
    return " │ ".join(parts)


def to_device(batch: dict, device: str) -> dict:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


class Trainer:
    is_primary = True
    def __init__(self, model: StylePrefixT5, tokenizer, train_rows, val_rows, embeddings, config: TrainConfig, out_dir: Path, device: str, dtype: torch.dtype, run_metadata: dict | None = None):
        self.model, self.tokenizer, self.config = model.to(device), tokenizer, config
        self.train_rows, self.val_rows = list(train_rows), list(val_rows)[: config.max_val_examples]
        self.out_dir, self.device, self.dtype = Path(out_dir), device, dtype
        self.collate = Collator(tokenizer, embeddings, config, model.config.style_dim if model.projector is not None else 0)
        self.run_metadata = run_metadata or {}
        self.log_path = self.out_dir / "logs/train_log.jsonl"
        (self.out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(self._parameter_groups(), weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self._schedule)
        self.state = {"step": 0, "epoch": 0, "position": 0, "best_val_loss": math.inf, "best_step": 0, "stale": 0, "history": []}

    # ----------------------------------------------------------------- setup
    def _parameter_groups(self):
        groups = {"projector": [], "style_adapter": [], "lora": [], "full": []}
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("projector."):
                groups["projector"].append(parameter)
            elif is_style_parameter(name):
                groups["style_adapter"].append(parameter)
            elif "lora_" in name:
                groups["lora"].append(parameter)
            else:
                groups["full"].append(parameter)
        rates = {"projector": self.config.lr_projector, "style_adapter": self.config.lr_style_adapter or self.config.lr_projector, "lora": self.config.lr_lora, "full": self.config.lr_full}
        output = [{"params": params, "lr": rates[name], "name": name} for name, params in groups.items() if params]
        if self.config.adam_beta2_style is not None:
            for group in output:
                if group["name"] in ("projector", "style_adapter"):
                    group["betas"] = (0.9, self.config.adam_beta2_style)
        if not output:
            raise RuntimeError("no trainable parameters")
        return output

    def _schedule(self, step: int) -> float:
        warmup = max(self.config.warmup_steps, 1)
        if step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(self.config.max_steps - warmup, 1), 1.0)
        if self.config.schedule == "linear":
            return 1.0 - progress
        if self.config.schedule == "cosine":
            return 0.5 * (1 + math.cos(math.pi * progress))
        return 1.0

    def autocast(self):
        if self.device.startswith("cuda") and self.dtype == torch.bfloat16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    # ------------------------------------------------------------ checkpoints
    def save_last(self) -> None:
        torch.save({"trainable": self.model.trainable_state_dict(), "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(), "state": self.state, "rng": rng_state(), "model_config": self.model.config.to_dict()}, self.out_dir / "checkpoints/last.pt.tmp")
        (self.out_dir / "checkpoints/last.pt.tmp").replace(self.out_dir / "checkpoints/last.pt")

    def resume(self) -> bool:
        path = self.out_dir / "checkpoints/last.pt"
        if not path.exists():
            return False
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["trainable"], strict=False)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.state = payload["state"]
        restore_rng_state(payload["rng"])
        console.info(f"resumed from {path}: step {self.state['step']}, epoch {self.state['epoch']}, batch position {self.state['position']}, best val {self.state['best_val_loss']:.4f}")
        return True

    # ------------------------------------------------------------- training
    def _epoch_batches(self, epoch: int) -> list[list[int]]:
        order = list(range(len(self.train_rows)))
        random.Random(stable_seed(self.config.seed, "epoch", epoch)).shuffle(order)
        size = self.config.batch_size
        return [order[i:i + size] for i in range(0, len(order), size)]

    def _loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        with self.autocast():
            output = self.model(batch["input_ids"], batch["attention_mask"], style=batch["style"], labels=batch["labels"])
        loss, extras = output.loss.float(), {}
        cf = self.config.counterfactual
        if cf.enabled and batch["style"] is not None:
            index = derangement_roll(batch["authors"])
            if index is not None:
                with self.autocast(), (dropout_disabled(self.model) if cf.dropout_free else nullcontext()):
                    correct = self.model.sequence_nll(batch["input_ids"], batch["attention_mask"], batch["labels"], style=batch["style"])
                    swapped = self.model.sequence_nll(batch["input_ids"], batch["attention_mask"], batch["labels"], style=batch["style"][index.to(self.device)])
                hinge = counterfactual_hinge(correct, swapped, cf.margin).mean()
                loss = loss + cf.weight * hinge
                extras["counterfactual_hinge"] = float(hinge.detach())
        return loss, extras

    def _grad_norm(self, predicate) -> float:
        total = 0.0
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None and predicate(name):
                total += float(parameter.grad.detach().float().pow(2).sum())
        return math.sqrt(total)

    def _backward_group(self, group, window):
        extras = {}
        for indices in group:
            batch = to_device(self.collate([self.train_rows[i] for i in indices]), self.device)
            loss, extras = self._loss(batch)
            (loss / len(group)).backward()
            window['loss'] += float(loss.detach())
            window['micro'] += 1
            window['tokens'] += int((batch['labels'] != -100).sum()) + int(batch['attention_mask'].sum())
            window['examples'] += len(indices)
        return float(loss.detach()), extras

    def _synchronize_window(self, window):
        return window

    def train(self) -> dict:
        config = self.config
        started = time.perf_counter()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.device)
        window = {"loss": 0.0, "micro": 0, "tokens": 0, "examples": 0, "t0": time.perf_counter()}
        stop = self.state["step"] >= config.max_steps or self.state["stale"] >= config.patience
        bar = progress(total=config.max_steps, initial=self.state["step"], desc="train", unit="step", disable=not self.is_primary)
        while not stop and self.state["epoch"] < config.max_epochs:
            batches = self._epoch_batches(self.state["epoch"])
            while self.state["position"] < len(batches):
                self.model.train()
                group = batches[self.state["position"]: self.state["position"] + config.accumulation_steps]
                self.state["position"] += len(group)
                loss, extras = self._backward_group(group, window)
                projector_norm = self._grad_norm(lambda n: n.startswith("projector."))
                lora_norm = self._grad_norm(lambda n: "lora_" in n)
                adapter_norm = self._grad_norm(lambda n: n.startswith("style_adapter.")) if self.model.style_adapter is not None else None
                total_norm = float(nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], config.max_grad_norm))
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.state["step"] += 1
                step = self.state["step"]
                bar.update(1)
                bar.set_postfix(epoch=self.state["epoch"], loss=f"{loss:.4f}", best_val=f"{self.state['best_val_loss']:.4f}", stale=self.state["stale"])
                if step % config.log_every == 0:
                    window = self._synchronize_window(window)
                    seconds = max(time.perf_counter() - window["t0"], 1e-9)
                    record = {"type": "train", "step": step, "epoch": self.state["epoch"], "loss": window["loss"] / max(window["micro"], 1),
                              "lr": [group["lr"] for group in self.optimizer.param_groups], "grad_norm_projector": projector_norm,
                              "grad_norm_lora": lora_norm, "grad_norm_total": total_norm, "examples_per_second": window["examples"] / seconds,
                              "tokens_per_second": window["tokens"] / seconds, **extras}
                    if adapter_norm is not None:
                        record["grad_norm_style_adapter"] = adapter_norm
                        gates = self.model.style_adapter.gate_values()
                        if gates:
                            record["mean_gate"] = float(np.mean(gates))
                    # Cumulative wall-clock training time (survives --resume via state).
                    self.state["train_seconds"] = self.state.get("train_seconds", 0.0) + seconds
                    record["train_seconds_total"] = self.state["train_seconds"]
                    if self.device.startswith("cuda"):
                        record["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
                    if self.is_primary:
                        append_jsonl(self.log_path, [record])
                        tqdm.write(format_train_record(record, config.max_steps))
                    window = {"loss": 0.0, "micro": 0, "tokens": 0, "examples": 0, "t0": time.perf_counter()}
                if step % config.eval_every == 0:
                    stop = self._evaluate_and_checkpoint()
                if step >= config.max_steps:
                    stop = True
                if stop:
                    break
            if not stop:
                self.state["epoch"] += 1
                self.state["position"] = 0
        bar.close()
        if not self.state["history"] or self.state["history"][-1]["step"] != self.state["step"]:
            self._evaluate_and_checkpoint()
        self.save_last()
        summary = {"best_val_loss": self.state["best_val_loss"], "best_step": self.state["best_step"], "steps": self.state["step"], "epochs": self.state["epoch"], "training_seconds_this_session": time.perf_counter() - started,
                   "training_seconds_total": self.state.get("train_seconds"), "history": self.state["history"], **self.run_metadata}
        if self.device.startswith("cuda"):
            summary["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
        if self.is_primary:
            write_json(self.out_dir / "train_summary.json", summary)
        return summary

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def validation_losses(self) -> dict:
        """Token-weighted NLL under correct, in-batch swapped and zero styles."""
        self.model.eval()
        totals = {"correct": 0.0, "swapped": 0.0, "zero": 0.0}
        tokens = swapped_tokens = 0
        size = self.config.eval_batch_size
        for offset in progress(range(0, len(self.val_rows), size), desc="validate", unit="batch", leave=False):
            batch = to_device(self.collate(self.val_rows[offset:offset + size]), self.device)
            count = (batch["labels"] != -100).sum(1)
            with self.autocast():
                nll = self.model.sequence_nll(batch["input_ids"], batch["attention_mask"], batch["labels"], style=batch["style"])
            totals["correct"] += float((nll * count).sum())
            tokens += int(count.sum())
            if batch["style"] is None:
                continue
            index = derangement_roll(batch["authors"])
            with self.autocast():
                zero = self.model.sequence_nll(batch["input_ids"], batch["attention_mask"], batch["labels"], style=torch.zeros_like(batch["style"]))
            totals["zero"] += float((zero * count).sum())
            if index is not None:
                with self.autocast():
                    swapped = self.model.sequence_nll(batch["input_ids"], batch["attention_mask"], batch["labels"], style=batch["style"][index.to(self.device)])
                totals["swapped"] += float((swapped * count).sum())
                swapped_tokens += int(count.sum())
        output = {"val_loss": totals["correct"] / max(tokens, 1)}
        if self.model.projector is not None:
            output["val_loss_zero_style"] = totals["zero"] / max(tokens, 1)
            if swapped_tokens:
                output["val_loss_swapped_style"] = totals["swapped"] / swapped_tokens
                output["style_gap_swapped_minus_correct"] = output["val_loss_swapped_style"] - output["val_loss"]
        return output

    def _evaluate_and_checkpoint(self) -> bool:
        metrics = self.validation_losses()
        record = {"type": "eval", "step": self.state["step"], "epoch": self.state["epoch"], **metrics}
        improved = metrics["val_loss"] < self.state["best_val_loss"] - self.config.min_delta
        if improved:
            self.state.update(best_val_loss=metrics["val_loss"], best_step=self.state["step"], stale=0)
            save_checkpoint(self.model, self.out_dir / "checkpoints/best.pt", {"step": self.state["step"], "val_metrics": metrics, **self.run_metadata})
        else:
            self.state["stale"] += 1
        record["best_val_loss"], record["stale"] = self.state["best_val_loss"], self.state["stale"]
        self.state["history"].append(record)
        append_jsonl(self.log_path, [record])
        tqdm.write(format_eval_record(record, improved, self.config.patience))
        self.save_last()
        return self.state["stale"] >= self.config.patience
