"""Configuration, IO, seeding, device and provenance utilities."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch

# transformers would otherwise fetch a second, auto-converted safetensors copy
# of every .bin-only checkpoint in a background thread (doubling downloads).
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "true")

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "artifacts/style_transfer_v1"


def progress(iterable=None, **kwargs):
    """tqdm with log-friendly defaults (slower refresh when not on a terminal)."""
    from tqdm.auto import tqdm
    interactive = sys.stderr.isatty()
    kwargs.setdefault("dynamic_ncols", True)
    kwargs.setdefault("mininterval", 0.5 if interactive else 10.0)
    kwargs.setdefault("file", sys.stderr)
    return tqdm(iterable, **kwargs)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``."""
    output = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = deep_merge(output[key], value)
        else:
            output[key] = copy.deepcopy(value)
    return output


def load_config(path: str | Path) -> dict:
    """Load a JSON config; ``"extends"`` (relative path) is resolved recursively."""
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    parent = config.pop("extends", None)
    if parent:
        config = deep_merge(load_config(path.parent / parent), config)
    config.setdefault("_config_files", []).append(str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path))
    return config


def config_hash(config: dict) -> str:
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    return sha256_text(json.dumps(clean, sort_keys=True))[:16]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def guard_output_path(path: str | Path) -> Path:
    """Refuse writes outside the v1 namespace so historical artifacts stay intact."""
    path = resolve_path(path).resolve()
    if not path.is_relative_to(ARTIFACT_ROOT.resolve()):
        raise ValueError(f"style_transfer_v1 outputs must live under {ARTIFACT_ROOT}: {path}")
    return path


# --------------------------------------------------------------------------- #
# Hashing and IO
# --------------------------------------------------------------------------- #
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(seed: int, *parts: object) -> int:
    """Same derivation as :func:`style_graphs.experiments.stable_seed`."""
    value = "|".join((str(seed), *(str(part) for part in parts)))
    return int(hashlib.sha256(value.encode()).hexdigest()[:16], 16) % (2**32)


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A crash can leave one partial trailing line; resumable
                    # writers simply regenerate that record.
                    continue


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# Seeds, devices, precision
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> str:
    """Accept ``auto``, ``cpu`` or ``cuda:N``; fail loudly on unavailable GPUs.

    With ``CUDA_VISIBLE_DEVICES=3`` the selected GPU is addressed as ``cuda:0``.
    """
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        requested = "cuda:0"
    if not requested.startswith("cuda:"):
        raise ValueError(f"unsupported device: {requested}")
    index = int(requested.split(":", 1)[1])
    if not torch.cuda.is_available():
        raise RuntimeError(f"{requested} requested but CUDA is unavailable")
    if index >= torch.cuda.device_count():
        raise RuntimeError(
            f"{requested} requested but only {torch.cuda.device_count()} visible GPU(s); "
            "remember CUDA_VISIBLE_DEVICES renumbers devices from 0"
        )
    return requested


def resolve_precision(requested: str, device: str) -> torch.dtype:
    """``auto`` -> bf16 on GPUs that support it, otherwise fp32."""
    if requested == "fp32" or device == "cpu":
        if requested == "bf16" and device == "cpu":
            from .console import warn
            warn("bf16 requested on CPU; using fp32")
        return torch.float32
    supported = torch.cuda.is_bf16_supported()
    if requested == "bf16" and not supported:
        raise RuntimeError("bf16 requested but unsupported on this GPU")
    if requested in {"bf16", "auto"} and supported:
        return torch.bfloat16
    return torch.float32


def rng_state() -> dict:
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(state["cuda"])
        except RuntimeError:
            from .console import warn
            warn("CUDA RNG state not restored (device count changed)")


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
TRACKED_PACKAGES = (
    "torch", "transformers", "peft", "accelerate", "tokenizers", "sentencepiece",
    "torch_geometric", "spacy", "en_core_web_sm", "numpy", "scikit-learn",
    "mutual-implication-score", "networkx",
)


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:  # git unavailable is not fatal for provenance
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


_FILE_HASH_CACHE: dict[tuple, str] = {}


def cached_file_hash(path: str | Path) -> str:
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _FILE_HASH_CACHE:
        _FILE_HASH_CACHE[key] = sha256_file(path)
    return _FILE_HASH_CACHE[key]


def environment_manifest(device: str | None = None, extra_files: Iterable[str | Path] = ()) -> dict:
    gpu = None
    if device and device.startswith("cuda") and torch.cuda.is_available():
        index = int(device.split(":", 1)[1]) if ":" in device else 0
        properties = torch.cuda.get_device_properties(index)
        gpu = {
            "name": properties.name, "total_memory_bytes": properties.total_memory,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version,
        "platform": platform.platform(), "packages": package_versions(),
        "cuda_build": torch.version.cuda, "git": git_state(), "device": device, "gpu": gpu,
        "files": {str(path): cached_file_hash(path) for path in extra_files if Path(path).exists()},
        "argv": sys.argv,
    }


class ThroughputMeter:
    """Accumulates examples/tokens per second and peak GPU memory."""

    def __init__(self, device: str):
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.started = time.perf_counter()
        self.examples = 0
        self.tokens = 0
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(self.device)

    def update(self, examples: int, tokens: int) -> None:
        self.examples += examples
        self.tokens += tokens

    def snapshot(self) -> dict:
        seconds = max(time.perf_counter() - self.started, 1e-9)
        output = {
            "examples_per_second": self.examples / seconds,
            "tokens_per_second": self.tokens / seconds, "seconds": seconds,
        }
        if self.device.startswith("cuda"):
            output["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated(self.device))
        return output
