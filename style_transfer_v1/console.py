"""Structured, readable terminal output shared by every style_transfer_v1 script.

Layout conventions (stdout; progress bars go to stderr):

    ══════════════ Script title ══════════════
      config      configs/style_transfer_v1/base.json
      device      cuda:0 (NVIDIA RTX A6000)

    ── [1/4] Step name ─────────────────────────
      key         value
      ✔ check passed      detail
      ✘ check failed      detail
      ! warning
      → output written to …
      done in 12.3s

All printing goes through ``tqdm.write`` so lines never collide with
progress bars.  Machine-readable results still go to JSON/JSONL files.
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from contextlib import contextmanager
from typing import Any, Iterable, Sequence

WIDTH = 78
_STEP = {"index": 0, "total": 0}


def _emit(text: str = "") -> None:
    from tqdm.auto import tqdm
    tqdm.write(text)


def quiet_libraries() -> None:
    """Silence noisy third-party warnings that bury our own output."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*legacy behaviour.*")
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="torch_geometric")
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except ImportError:
        pass
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


# --------------------------------------------------------------------------- #
# Headers
# --------------------------------------------------------------------------- #
def banner(title: str, **fields: Any) -> None:
    """Script header; ``fields`` are printed as an aligned key/value block."""
    quiet_libraries()
    _emit()
    _emit(f" {title} ".center(WIDTH, "═"))
    if fields:
        kv({key.replace("_", " "): value for key, value in fields.items()})


def plan(total: int) -> None:
    """Declare the number of numbered steps that follow."""
    _STEP.update(index=0, total=total)


def section(title: str) -> None:
    """Numbered step header when :func:`plan` was called, else a plain section."""
    if _STEP["total"]:
        _STEP["index"] += 1
        title = f"[{_STEP['index']}/{_STEP['total']}] {title}"
    _emit()
    _emit(f"── {title} ".ljust(WIDTH, "─"))


@contextmanager
def step(title: str):
    """Section that reports its own elapsed time."""
    section(title)
    started = time.perf_counter()
    yield
    _emit(f"  done in {format_seconds(time.perf_counter() - started)}")


# --------------------------------------------------------------------------- #
# Body lines
# --------------------------------------------------------------------------- #
def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value != value:  # NaN
            return "nan"
        if value == 0:
            return "0"
        return f"{value:.2e}" if abs(value) < 1e-4 or abs(value) >= 1e6 else f"{value:.4f}"
    if isinstance(value, int) and abs(value) >= 10_000:
        return f"{value:,}"
    if isinstance(value, dict) and {"estimate", "ci_low", "ci_high"} <= set(value):
        return f"{format_value(value['estimate'])}  [95% CI {format_value(value['ci_low'])}, {format_value(value['ci_high'])}]"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {format_value(v)}" for k, v in value.items()) or "—"
    if isinstance(value, (list, tuple)) and len(value) > 8:
        return f"[{', '.join(map(str, value[:8]))}, … +{len(value) - 8}]"
    return str(value)


def kv(fields: dict, indent: int = 2) -> None:
    """Aligned ``key  value`` lines; nested dicts are indented one level."""
    if not fields:
        return
    width = min(max(len(str(k)) for k in fields), 40)
    pad = " " * indent
    for key, value in fields.items():
        nested = isinstance(value, dict) and not ({"estimate", "ci_low"} <= set(value))
        if nested and (len(value) > 6 or any(isinstance(v, (dict, list)) for v in value.values())):
            _emit(f"{pad}{key}")
            kv(value, indent + 4)
        else:
            _emit(f"{pad}{str(key):<{width}}  {format_value(value)}")


def info(message: str) -> None:
    _emit(f"  {message}")


def warn(message: str) -> None:
    _emit(f"  ! {message}")


def output(path: Any, what: str = "") -> None:
    _emit(f"  → {what + ': ' if what else ''}{path}")


def check(name: str, passed: bool, detail: str = "", width: int = 38) -> bool:
    _emit(f"  {'✔' if passed else '✘'} {name:<{width}} {detail}".rstrip())
    return passed


def table(rows: Sequence[dict], columns: Sequence[str] | None = None, indent: int = 2) -> None:
    """Fixed-width table of dict rows."""
    if not rows:
        info("(no rows)")
        return
    columns = list(columns or rows[0].keys())
    cells = [[format_value(row.get(column, "")) for column in columns] for row in rows]
    widths = [max(len(column), *(len(cell[i]) for cell in cells)) for i, column in enumerate(columns)]
    pad = " " * indent
    _emit(pad + "  ".join(column.ljust(w) for column, w in zip(columns, widths)))
    _emit(pad + "  ".join("─" * w for w in widths))
    for cell in cells:
        _emit(pad + "  ".join(value.ljust(w) for value, w in zip(cell, widths)))


def text_block(label: str, text: str, width: int = WIDTH - 16) -> None:
    """Wrapped, labelled text (for example generations)."""
    import textwrap
    lines = textwrap.wrap(text or "(empty)", width) or ["(empty)"]
    _emit(f"  {label:<12} {lines[0]}")
    for line in lines[1:]:
        _emit(f"  {'':<12} {line}")


def summary(passed: bool | None, message: str) -> None:
    """Final verdict line of a script."""
    _emit()
    symbol = {True: "✔ PASS", False: "✘ FAIL", None: "■ DONE"}[passed]
    _emit(f" {symbol}: {message} ".center(WIDTH, "═"))
    _emit()


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s" if hours else f"{minutes}m{seconds:02d}s"


def format_bytes(value: float | None) -> str:
    if not value:
        return "—"
    return f"{value / 1e9:.2f} GB"


def counts(values: Iterable) -> str:
    from collections import Counter
    return ", ".join(f"{key}: {count}" for key, count in sorted(Counter(values).items(), key=lambda kv: str(kv[0])))


def rel(path: Any) -> str:
    """Path relative to the repository root when possible (shorter, readable)."""
    from pathlib import Path
    from .common import ROOT
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
