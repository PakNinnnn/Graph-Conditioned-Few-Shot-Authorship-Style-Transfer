"""Evaluation metrics.

STYLL / TinyStyler metric definitions are reproduced from
``TinyStyler/authorship_evaluation/styll_eval_metrics/evaluation_metrics.py``
(Patel et al. 2024; Horvitz et al. 2024), including ``clean_fp_error``,
the angular similarity, the AWAY/TOWARDS/SIM rescalings, and
``JOINT = sqrt(sqrt(AWAY * TOWARDS) * SIM)``.  Set-level style embeddings come
from LUAR (``LUAR.pth`` TorchScript, 32-token inputs, one episode per set),
SIM from the Mutual Implication Score.  These evaluators are independent of
the GCN used for conditioning.
"""

from __future__ import annotations

import math
from statistics import mean
from typing import Callable, Sequence

import numpy as np
import torch

from . import console


# --------------------------------------------------------------------------- #
# Exact STYLL formulas
# --------------------------------------------------------------------------- #
def clean_fp_error(value) -> float:
    if not isinstance(value, float):
        value = float(np.asarray(value).reshape(-1)[0])
    value = min(max(value, 0.0), 1.0)
    if 0.99999 < value < 1.0:
        value = 1.0
    elif 0.0 < value < 0.00001:
        value = 0.0
    return value


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64).reshape(-1), np.asarray(b, dtype=np.float64).reshape(-1)
    return clean_fp_error(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))


def asim(a, b) -> float:
    return 1 - np.arccos(_cosine(a, b)) / np.pi


def away_score(embedding, source_embedding) -> float:
    return clean_fp_error(1.0 - ((asim(embedding, source_embedding) + 1.0) / 2.0))


def towards_score(embedding, target_embedding) -> float:
    return clean_fp_error((asim(embedding, target_embedding) + 1.0) / 2.0)


def scaled_away_towards(transferred_embedding, source_embedding, target_embedding) -> tuple[float, float]:
    away = away_score(transferred_embedding, source_embedding)
    away_max = away_score(target_embedding, source_embedding)
    away_scaled = clean_fp_error(min(away, away_max) / away_max) if away_max > 0 else 0.0
    towards = towards_score(transferred_embedding, target_embedding)
    towards_min = towards_score(source_embedding, target_embedding)
    towards_scaled = clean_fp_error(max(towards - towards_min, 0) / (1.0 - towards_min)) if towards_min < 1 else 0.0
    return away_scaled, towards_scaled


def scaled_sim(sim: float, sim_min: float) -> float:
    return clean_fp_error(max(sim - sim_min, 0) / (1.0 - sim_min)) if sim_min < 1 else 0.0


def joint(away: float, towards: float, sim: float) -> float:
    return clean_fp_error(((away * towards) ** 0.5 * sim) ** 0.5)


def styll_pair_scores(*, source_embedding, target_embedding, transferred_embedding, sim_value: float, sim_min_value: float) -> dict:
    """Scores for one (source author -> target author) direction."""
    away, towards = scaled_away_towards(transferred_embedding, source_embedding, target_embedding)
    sim = scaled_sim(sim_value, sim_min_value)
    return {"away": away, "towards": towards, "sim": sim, "joint": joint(away, towards, sim), "sim_raw": sim_value, "sim_min_raw": sim_min_value}


def tinystyler_rerank_score(away: float, towards: float, mis: float) -> float:
    """Unnormalised candidate score used in TinyStyler ``filter_to_best_result``."""
    return ((towards * away) ** 0.5 * mis) ** 0.5


# --------------------------------------------------------------------------- #
# Evaluator models (lazy, frozen)
# --------------------------------------------------------------------------- #
class LUAREmbedder:
    """Set-level LUAR embedding exactly as ``styll_eval_metrics/uar.py``."""

    def __init__(self, checkpoint: str, tokenizer_name: str = "sentence-transformers/paraphrase-distilroberta-base-v1", device: str = "cpu"):
        from transformers import AutoTokenizer
        self.model = torch.jit.load(checkpoint, map_location=device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.device = device

    @torch.no_grad()
    def embed_set(self, texts: Sequence[str]) -> np.ndarray:
        data = self.tokenizer(list(texts), max_length=32, padding="max_length", truncation=True, return_tensors="pt")
        input_ids = data["input_ids"].unsqueeze(1).unsqueeze(1).transpose(0, 2).to(self.device)
        mask = data["attention_mask"].unsqueeze(1).unsqueeze(1).transpose(0, 2).to(self.device)
        embedding, _ = self.model((input_ids, mask))
        return embedding.detach().float().cpu().numpy().reshape(-1)


class MeanPooledEmbedder:
    """Mean of per-text mean-pooled embeddings (Wegmann Style-Embedding etc.)."""

    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 512):
        from .encoders import WegmannStyleEncoder
        self.encoder = WegmannStyleEncoder(model_name, device=device, max_length=max_length)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        return self.encoder.embed_texts(list(texts)).numpy()

    def embed_set(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_texts(texts).mean(0)


class MISScorer:
    """Mutual Implication Score; identical strings score 1.0 (as in STYLL)."""

    def __init__(self, device: str = "cpu", batch_size: int = 32):
        from mutual_implication_score import MIS
        console.info("loading Mutual Implication Score model …")
        self.mis = MIS(device=device)
        self.batch_size = batch_size

    def score(self, a: Sequence[str], b: Sequence[str]) -> list[float]:
        if not a:
            return []
        scores = self._compute(list(a), list(b))
        return [1.0 if x == y else float(score) for score, x, y in zip(scores, a, b)]


    def _compute(self, a: list[str], b: list[str]) -> list[float]:
        """Same computation as ``MIS.compute`` (sigmoid of TwoFoldRoberta on the
        (a,b) and (b,a) encodings), re-implemented because the upstream
        ``float(array)`` cast fails under NumPy >= 2.x."""
        from .common import progress
        tokenizer, model, device = self.mis.tokenizer, self.mis.model, self.mis.device
        scores = []
        starts = range(0, len(a), self.batch_size)
        for start in progress(starts, desc="MIS", unit="batch", disable=len(starts) < 8):
            x, y = a[start:start + self.batch_size], b[start:start + self.batch_size]
            with torch.no_grad():
                direct = tokenizer(x, y, padding=True, truncation="longest_first", return_tensors="pt").to(device)
                reverse = tokenizer(y, x, padding=True, truncation="longest_first", return_tensors="pt").to(device)
                prob = torch.sigmoid(model(direct, reverse))
            scores.extend(prob.float().cpu().reshape(-1).tolist())
        return scores


class SimCSEScorer:
    """``princeton-nlp/sup-simcse-roberta-large`` cosine rescaled to [0,1] (TinyStyler alt-sim)."""

    def __init__(self, device: str = "cpu", model_name: str = "princeton-nlp/sup-simcse-roberta-large", batch_size: int = 32):
        from transformers import AutoModel, AutoTokenizer
        console.info(f"loading SimCSE {model_name} …")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device, self.batch_size = device, batch_size

    @torch.no_grad()
    def _embed(self, texts):
        from .common import progress
        outputs = []
        for offset in progress(range(0, len(texts), self.batch_size), desc="simcse", unit="batch", leave=False, disable=len(texts) <= 8 * self.batch_size):
            inputs = self.tokenizer(list(texts[offset:offset + self.batch_size]), padding=True, truncation=True, return_tensors="pt").to(self.device)
            outputs.append(self.model(**inputs, return_dict=True).pooler_output.float())
        return torch.cat(outputs)

    def score(self, a: Sequence[str], b: Sequence[str]) -> list[float]:
        if not a:
            return []
        sims = torch.nn.functional.cosine_similarity(self._embed(a), self._embed(b))
        return ((sims + 1) / 2).cpu().tolist()


class AcceptabilityScorer:
    """Grammaticality: P(acceptable) from a CoLA classifier."""

    def __init__(self, model_name: str = "textattack/roberta-base-CoLA", acceptable_label: int = 1, device: str = "cpu", batch_size: int = 64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        console.info(f"loading acceptability model {model_name} …")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.label, self.device, self.batch_size = acceptable_label, device, batch_size

    @torch.no_grad()
    def score(self, texts: Sequence[str]) -> list[float]:
        output = []
        for offset in range(0, len(texts), self.batch_size):
            inputs = self.tokenizer(list(texts[offset:offset + self.batch_size]), padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            output.extend(self.model(**inputs).logits.float().softmax(-1)[:, self.label].cpu().tolist())
        return output


class PerplexityScorer:
    """Fluency: per-text perplexity under a held-out causal LM."""

    def __init__(self, model_name: str = "gpt2-large", device: str = "cpu", batch_size: int = 16):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        console.info(f"loading perplexity model {model_name} …")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.device, self.batch_size = device, batch_size

    @torch.no_grad()
    def score(self, texts: Sequence[str]) -> list[float]:
        output = []
        for offset in range(0, len(texts), self.batch_size):
            batch = [self.tokenizer.bos_token + text for text in texts[offset:offset + self.batch_size]]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            logits = self.model(**inputs).logits[:, :-1].float()
            labels = inputs["input_ids"][:, 1:].masked_fill(inputs["attention_mask"][:, 1:] == 0, -100)
            losses = torch.nn.functional.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")
            counts = (labels != -100).sum(1).clamp_min(1)
            output.extend(torch.exp(losses.sum(1) / counts).cpu().tolist())
        return output


# --------------------------------------------------------------------------- #
# Surface metrics
# --------------------------------------------------------------------------- #
def distinct_n(texts: Sequence[str], n: int) -> float:
    grams, total = set(), 0
    for text in texts:
        tokens = text.lower().split()
        for index in range(len(tokens) - n + 1):
            grams.add(tuple(tokens[index:index + n]))
            total += 1
    return len(grams) / total if total else 0.0


def copy_rate(outputs: Sequence[str], inputs: Sequence[str], threshold: float = 0.9) -> float:
    from .quality import copy_ratio, normalize
    flags = [normalize(o) == normalize(i) or copy_ratio(o, i) >= threshold for o, i in zip(outputs, inputs)]
    return float(np.mean(flags)) if flags else 0.0


def safe_mean(values: Sequence[float]) -> float:
    values = [value for value in values if value is not None and not math.isnan(value)]
    return float(mean(values)) if values else float("nan")


# --------------------------------------------------------------------------- #
# Author-clustered bootstrap (paired when two systems share tasks)
# --------------------------------------------------------------------------- #
def clustered_bootstrap(
    rows: Sequence[dict], value: Callable[[Sequence[dict]], float], *, cluster_key: str = "target_author",
    samples: int = 2000, seed: int = 20261104, alpha: float = 0.05,
) -> dict:
    clusters: dict[str, list[dict]] = {}
    for row in rows:
        clusters.setdefault(str(row[cluster_key]), []).append(row)
    names = sorted(clusters)
    rng = np.random.default_rng(seed)
    estimate = value(rows)
    draws = []
    for _ in range(samples):
        picked = rng.choice(len(names), size=len(names), replace=True)
        sample = [row for index in picked for row in clusters[names[index]]]
        result = value(sample)
        if result is not None and not math.isnan(result):
            draws.append(result)
    if not draws:
        return {"estimate": estimate, "ci_low": float("nan"), "ci_high": float("nan"), "clusters": len(names)}
    return {"estimate": estimate, "ci_low": float(np.quantile(draws, alpha / 2)), "ci_high": float(np.quantile(draws, 1 - alpha / 2)), "clusters": len(names), "samples": len(draws)}
