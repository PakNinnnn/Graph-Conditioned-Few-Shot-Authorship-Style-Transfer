"""Phase A encoder diagnostics: shared data access, structural count features and retrieval scoring.

Everything here is development-only. Vocabularies and IDF weights are fitted on the matched
Blog *training-fit* authors only (``matched_blog.pt['train']``); validation retrieval posts are
used solely for evaluation on the frozen fairness protocol. The sealed test split is never read.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import resolve_path
from .fair_protocol import paired_author_ci, rank_metrics

ROOT = Path(__file__).resolve().parents[1]
FAIR = ROOT / "artifacts/style_transfer_v1/fairness_v1"
PHASE = ROOT / "artifacts/style_transfer_v1/encoder_phaseA_v1"
PROTOCOL = FAIR / "protocol/retrieval.json"
MATCHED = FAIR / "matched_blog.pt"
VOCABULARY = ROOT / "assets/graph_vocabulary.json"

# Edge families in compact records (graph_text_data.rich_post).
SEQUENTIAL, DEPENDENCY, HIERARCHY = 1, 2, 3


# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
def load_protocol() -> dict:
    return json.loads(PROTOCOL.read_text())


def protocol_post_ids(protocol: dict) -> list[str]:
    return sorted({r["post_id"] for d in protocol["draws"] for rows in d["posts"].values() for r in rows})


def load_vocabulary() -> dict:
    """Frozen node / edge label vocabulary (fitted on training posts only; shipped in assets/)."""
    return json.loads(VOCABULARY.read_text())


def load_matched() -> dict:
    return torch.load(MATCHED, map_location="cpu", weights_only=False)


def load_validation_graphs() -> dict:
    path = PHASE / "data/validation_graphs.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/preprocessing/prepare_blog_validation_graphs.py")
    return torch.load(path, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------- #
# Structural count features
# --------------------------------------------------------------------------- #
def _forward_dependency(record: dict, edge_labels: list[str]):
    """(head, dependent, relation-name) for forward dependency arcs only (``dep:``)."""
    src, dst = record["edge_index"]
    out = []
    for i in np.flatnonzero(record["edge_family"] == DEPENDENCY):
        name = edge_labels[int(record["edge_type"][i])]
        if name.startswith("dep:"):
            out.append((int(src[i]), int(dst[i]), name[4:]))
    return out


def structure_counts(record: dict, node_labels: list[str], edge_labels: list[str], *, permute_dependents: bool = False,
                     seed: str = "") -> dict[str, Counter]:
    """Per-post count channels.

    node : delexicalised token-node labels (FUNC:/PUNCT:/POS:), plus sentence-length buckets
    edge : head-label | relation | dependent-label   (one per forward dependency arc)
    path : dependent | rel | head | rel | grandparent (two-arc upward chains)
    With ``permute_dependents`` the dependent labels are shuffled across the post's arcs: the head-label,
    relation and dependent-label multisets are kept exactly, only their coupling is destroyed (control).
    """
    ids = record["node_id"].astype(int)
    kinds = record["x"][:, 4:8].astype(np.float32)
    token = kinds[:, :3].sum(1) > 0
    labels = [node_labels[i] for i in ids]
    node = Counter(labels[i] for i in np.flatnonzero(token))
    sentence_sizes = np.expm1(record["x"][kinds[:, 3] > 0, 3].astype(np.float32))
    for size in sentence_sizes:
        node[f"SENTLEN:{min(int(size) // 5, 8)}"] += 1
    arcs = _forward_dependency(record, edge_labels)
    dependents = [d for _, d, _ in arcs]
    if permute_dependents and len(dependents) > 1:
        rng = random.Random(hashlib.sha256((seed + record["node_id"].tobytes().hex()).encode()).hexdigest())
        rng.shuffle(dependents)
    head_of = {}
    edge = Counter()
    for (h, _, r), d in zip(arcs, dependents):
        edge[f"{labels[h]}|{r}|{labels[d]}"] += 1
        head_of[d] = (h, r)
    path = Counter()
    for d, (h, r1) in head_of.items():
        if h in head_of:
            g, r2 = head_of[h]
            path[f"{labels[d]}|{r1}|{labels[h]}|{r2}|{labels[g]}"] += 1
    return {"node": node, "edge": edge, "path": path}


def fit_vocabulary(counters: list[Counter], min_posts: int) -> list[str]:
    df = Counter()
    for c in counters:
        df.update(c.keys())
    return sorted(k for k, v in df.items() if v >= min_posts)


def vectorize(counters: list[Counter], vocabulary: list[str]) -> np.ndarray:
    """Relative frequencies within a channel (rows sum to <= 1; out-of-vocabulary mass dropped)."""
    index = {k: i for i, k in enumerate(vocabulary)}
    out = np.zeros((len(counters), len(vocabulary)), dtype=np.float32)
    for row, c in enumerate(counters):
        total = sum(c.values()) or 1
        for k, v in c.items():
            j = index.get(k)
            if j is not None:
                out[row, j] = v / total
    return out


def idf_weights(matrix: np.ndarray) -> np.ndarray:
    df = (matrix > 0).sum(0)
    return np.log((1 + matrix.shape[0]) / (1 + df)).astype(np.float32) + 1.0


# --------------------------------------------------------------------------- #
# Retrieval on the frozen protocol (same rules as evaluate_fair_retrieval.py, unit_post_mean)
# --------------------------------------------------------------------------- #
def retrieval_rows(protocol: dict, vectors: dict[str, np.ndarray], *, k_values=None) -> list[dict]:
    """``vectors``: post_id -> embedding. Profiles are means of unit post vectors; cosine scoring."""
    authors = protocol["authors"]
    aindex = {a: i for i, a in enumerate(authors)}
    ids = list(vectors)
    index = {p: i for i, p in enumerate(ids)}
    matrix = np.stack([vectors[p] for p in ids]).astype(np.float64)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    rows = []
    for draw in protocol["draws"]:
        sel = draw["posts"]
        query = matrix[[index[sel[a][0]["post_id"]] for a in authors]]
        for k in (k_values or protocol["k_values"]):
            profile = np.stack([matrix[[index[r["post_id"]] for r in sel[a][1:1 + k]]].mean(0) for a in authors])
            profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-12)
            for i, a in enumerate(authors):
                pool = draw["candidates"][a]
                scores = profile[[aindex[b] for b in pool]] @ query[i]
                rows.append({"author": a, "repeat": draw["repeat"], "k": k, **rank_metrics(scores, pool.index(a))})
    return rows


def summarize(rows: list[dict], k_values=(1, 3, 5)) -> dict:
    return {str(k): {m: paired_author_ci([r for r in rows if r["k"] == k], metric=m) for m in ("r1", "r5", "mrr")}
            for k in k_values}


def paired(left: list[dict], right: list[dict], k: int, metric: str = "r1") -> dict:
    return paired_author_ci([r for r in left if r["k"] == k], [r for r in right if r["k"] == k], metric=metric)


def saved_rows(name: str, context: str = "native") -> list[dict]:
    data = json.loads((FAIR / f"retrieval/{name}.json").read_text())
    return [r for r in data["rows"] if r["context"] == context]


def save_json(path: Path, value) -> None:
    """Write once; refuse to overwrite an existing result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def dev_map(vectors, authors) -> dict:
    """Leave-one-out author retrieval over a set of posts (checkpoint selection; uses every pair, unlike sampled triplets).

    vectors: [n, d] tensor (any norm); authors: length-n labels. Each post queries all other posts. Returns
    mean average precision of same-author posts (MAP) and nearest-neighbour same-author rate (R@1), averaged over
    posts whose author has at least one other post."""
    import torch
    v = torch.nn.functional.normalize(vectors.float(), dim=1)
    lab = {a: i for i, a in enumerate(sorted(set(authors)))}
    y = torch.tensor([lab[a] for a in authors], device=v.device)
    sim = v @ v.T
    sim.fill_diagonal_(-float("inf"))
    order = sim.argsort(dim=1, descending=True)[:, :-1]                     # drop self (ranked last)
    rel = (y[order] == y[:, None]).float()
    n_rel = rel.sum(1)
    keep = n_rel > 0
    prec = rel.cumsum(1) / torch.arange(1, rel.shape[1] + 1, device=v.device)
    ap = (prec * rel).sum(1) / n_rel.clamp_min(1)
    return {"map": float(ap[keep].mean()), "r1": float(rel[keep, 0].mean())}
