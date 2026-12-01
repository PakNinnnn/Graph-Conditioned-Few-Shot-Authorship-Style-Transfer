"""Versioned development-only protocols and capacity-matched edge interventions.

Nothing in this module opens the sealed test split. Statistical units are authors,
not repeated episodes. A no-edge intervention retains the complete graph model:
its neighbour weights exist but receive no messages (not an equal-active-capacity claim).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

SCHEMA = "graph_fairness_dev_v1"
MODES = ("dependency", "hierarchy", "noedges", "rewired_dependency")


def implementation_hashes():
    directory = Path(__file__).parent
    return {name: file_digest(directory / name) for name in (
        "fair_protocol.py", "graph_text_data.py", "graph_contrastive.py")}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def retrieval_manifest(posts, *, candidates=100, repeats=3, seed=20261117):
    """One query and five nested profile posts per author/repeat; exact IDs frozen."""
    if repeats < 1:
        raise ValueError("need at least one repeat")
    authors = sorted(a for a, rows in posts.items()
                     if len({r["text_sha256"] for r in rows if 300 <= len(r["text"]) <= 3000}) >= 6)
    if not 2 <= candidates <= len(authors):
        raise ValueError(f"need 2 <= candidates <= eligible authors ({len(authors)})")
    draws = []
    for repeat in range(repeats):
        rng = random.Random(f"{seed}:posts:{repeat}")
        selections = {}
        for author in authors:
            unique = {r["text_sha256"]: r for r in posts[author] if 300 <= len(r["text"]) <= 3000}
            rows = rng.sample(sorted(unique.values(), key=lambda r: r["post_id"]), 6)
            selections[author] = [{k: r[k] for k in ("post_id", "text_sha256")} for r in rows]
        rng = random.Random(f"{seed}:candidates:{repeat}")
        pools = {a: rng.sample([b for b in authors if b != a], candidates - 1) + [a] for a in authors}
        draws.append({"repeat": repeat, "posts": selections, "candidates": pools})
    result = {"schema": SCHEMA, "split": "validation", "status": "reused_development_not_test",
              "seed": seed, "k_values": [1, 3, 5], "authors": authors,
              "candidate_count": candidates, "draws": draws,
              "query_posts": 1, "profile_posts_max": 5,
              "ties": "expected uniform random rank within exactly tied candidates",
              "primary_aggregation": "mean of unit-normalized per-post vectors, then L2 normalization",
              "context_tracks": ["native", "shared_luar_prefix32"],
              "official_test_authors_used": 0}
    result["protocol_sha256"] = digest(result)
    return result


def validate_manifest(manifest, posts):
    copy = dict(manifest)
    expected = copy.pop("protocol_sha256")
    if digest(copy) != expected or manifest["schema"] != SCHEMA or manifest["split"] != "validation":
        raise ValueError("manifest integrity/split failure")
    index = {r["post_id"]: (a, r) for a, rows in posts.items() for r in rows}
    if len(index) != sum(map(len, posts.values())):
        raise ValueError("duplicate post IDs in source data")
    authors = set(manifest["authors"])
    for draw in manifest["draws"]:
        if set(draw["posts"]) != authors or set(draw["candidates"]) != authors:
            raise ValueError("incomplete episode")
        for a, selection in draw["posts"].items():
            if len(selection) != 6 or len({r["post_id"] for r in selection}) != 6:
                raise ValueError("query/profile overlap")
            if len({r["text_sha256"] for r in selection}) != 6:
                raise ValueError("duplicate text in query/profile")
            for r in selection:
                actual_a, actual = index[r["post_id"]]
                if actual_a != a or actual["text_sha256"] != r["text_sha256"]:
                    raise ValueError("post content/author changed")
            pool = draw["candidates"][a]
            if len(set(pool)) != manifest["candidate_count"] or a not in pool or not set(pool) <= authors:
                raise ValueError("invalid candidate pool")


def rank_metrics(scores, true_index):
    """Expected R@k/MRR under uniform tie order; no optimistic rank-1 ties."""
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite retrieval scores")
    target = scores[true_index]
    better, tied = int((scores > target).sum()), int((scores == target).sum())
    ranks = np.arange(better + 1, better + tied + 1, dtype=float)
    return {"r1": float(np.mean(ranks <= 1)), "r5": float(np.mean(ranks <= 5)),
            "mrr": float(np.mean(1 / ranks)), "rank_expected": float(ranks.mean()),
            "ties": tied}


def paired_author_ci(left, right=None, *, metric="r1", draws=5000, seed=20261117):
    """Average repeats within authors, bootstrap authors; require exact pairing."""
    def grouped(rows):
        out = {}
        for row in rows:
            key = (row["author"], row["repeat"], row["k"])
            if key in out:
                raise ValueError("duplicate paired observation")
            out[key] = row[metric]
        return out
    l = grouped(left)
    r = grouped(right) if right is not None else {k: 0. for k in l}
    if l.keys() != r.keys() or not l:
        raise ValueError("unpaired/empty observations")
    authors = sorted({key[0] for key in l})
    values = np.array([np.mean([l[k] - r[k] for k in l if k[0] == a]) for a in authors])
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(draws)])
    return {"mean": float(values.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist(),
            "author_clusters": len(authors), "bootstrap_draws": draws}


def intervene(record, mode, seed=20261117, relation_labels=None):
    """Preserve nodes and parameters; only dependency endpoints or edge families vary.

    Rewiring uses directed double-edge swaps within each dependency relation and
    endpoint-node-kind pair. Thus per-node in/out degrees *per relation* and
    hierarchy edges are unchanged. Some short/rare-relation graphs cannot rewire;
    changed-edge fractions must be reported, not assumed nonzero.
    """
    if mode not in MODES:
        raise ValueError(mode)
    family = record["edge_family"]
    keep = np.isin(family, [2, 3] if mode in ("dependency", "rewired_dependency") else [3] if mode == "hierarchy" else [])
    result = dict(record)
    result["edge_index"] = record["edge_index"][:, keep].copy()
    for key in ("edge_type", "edge_family"):
        result[key] = record[key][keep].copy()
    if mode != "rewired_dependency":
        return result
    # Pure function: same post always gets the same intervention, in training and inference.
    h = hashlib.sha256(record["x"].tobytes() + record["node_id"].tobytes()
                       + record["edge_index"].tobytes() + record["edge_type"].tobytes()).hexdigest()
    rng = random.Random(f"{seed}:{h}")
    edges = result["edge_index"]
    kinds = record["x"][:, 4:8].argmax(1)
    inverse = {}
    sentence = {}
    if relation_labels is not None:
        labels = {label: i for i, label in enumerate(relation_labels)}
        inverse = {i: labels.get("rev:" + label[4:]) for i, label in enumerate(relation_labels) if label.startswith("dep:")}
        for i in np.flatnonzero(result["edge_family"] == 3):
            if relation_labels[int(result["edge_type"][i])] == "token_to_sentence":
                sentence[int(edges[0, i])] = int(edges[1, i])
    reverse_lookup = {(int(result["edge_type"][i]), int(edges[0, i]), int(edges[1, i])): int(i)
                      for i in range(edges.shape[1])}
    groups = {}
    for i in np.flatnonzero(result["edge_family"] == 2):
        u, v = edges[:, i]
        relation = int(result["edge_type"][i])
        if relation_labels is not None and (relation not in inverse or inverse[relation] is None):
            continue  # reverse edges move with their forward edge; unknown relations stay fixed
        groups.setdefault((relation, int(kinds[u]), int(kinds[v]), sentence.get(int(u)), sentence.get(int(v))), []).append(int(i))
    for indices in groups.values():
        if len(indices) < 2:
            continue
        occupied = {tuple(edges[:, i]) for i in indices}
        for _ in range(10 * len(indices)):
            i, j = rng.sample(indices, 2)
            a, b = map(int, edges[:, i]); c, d = map(int, edges[:, j])
            if a == c or b == d or a == d or c == b or (a, d) in occupied or (c, b) in occupied:
                continue
            relation = int(result["edge_type"][i])
            if relation_labels is not None:
                rev = inverse[relation]
                ri, rj = reverse_lookup.get((rev, b, a)), reverse_lookup.get((rev, d, c))
                if ri is None or rj is None:
                    continue
                del reverse_lookup[(rev, b, a)], reverse_lookup[(rev, d, c)]
                edges[0, ri], edges[0, rj] = d, b
                reverse_lookup[(rev, d, a)], reverse_lookup[(rev, b, c)] = ri, rj
            occupied.remove((a, b)); occupied.remove((c, d))
            occupied.update(((a, d), (c, b)))
            edges[1, i], edges[1, j] = d, b
    return result


def compact(graph):
    return {"x": graph.x.cpu().numpy().astype(np.float16),
            "node_id": graph.node_id.cpu().numpy().astype(np.int16),
            "edge_index": graph.edge_index.cpu().numpy().astype(np.int32),
            "edge_type": graph.edge_type.cpu().numpy().astype(np.int16),
            "edge_family": graph.edge_family.cpu().numpy().astype(np.int8)}
