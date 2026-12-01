"""Parallel graph building, InfoNCE loss and the fixed internal-dev triplets used for contrastive encoder training."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from style_graphs.vocabulary import ViewVocabulary

_WORKER: dict = {}


def _worker_init(vocabulary: dict, max_tokens: int, connectivity: str):
    from style_graphs import load_nlp
    torch.set_num_threads(1)
    _WORKER.update(nlp=load_nlp(), vocabulary=ViewVocabulary.from_dict(vocabulary), max_tokens=max_tokens, connectivity=connectivity)


def select_edges(graph, connectivity: str):
    """Edge families kept for a connectivity mode (same rule as ``RichStudyInputs.encode``)."""
    if connectivity in ("none", "transformer"):
        keep = graph.edge_family == -1
    else:
        keep = graph.edge_family == 3
        keep |= graph.edge_family == (1 if connectivity == "local" else 2 if connectivity in ("dependency", "hybrid") else -1)
    graph.edge_index, graph.edge_type, graph.edge_attr, graph.edge_family = graph.edge_index[:, keep], graph.edge_type[keep], graph.edge_attr[keep], graph.edge_family[keep]
    return graph


def _worker_graph(text: str):
    """Text -> compact encoded rich graph, or None (empty / unparsable / longer than ``max_tokens``; never truncated)."""
    from .graph_text_data import encode_rich_post, rich_post
    text = " ".join(text.split())
    if not text or len(text) > 12 * _WORKER["max_tokens"]:
        return None
    try:
        doc = _WORKER["nlp"](text)
        if sum(not token.is_space for token in doc) > _WORKER["max_tokens"]:
            return None
        graph = select_edges(encode_rich_post(rich_post(doc), _WORKER["vocabulary"]), _WORKER["connectivity"])
    except ValueError:
        return None
    # Compact numpy record: cheap to send between processes and to store (torch tensors would be
    # passed through shared memory one by one, which stalls the parent process).
    return {"x": graph.x.numpy().astype(np.float16), "edge_index": graph.edge_index.numpy().astype(np.int32),
            "edge_type": graph.edge_type.numpy().astype(np.int16), "edge_family": graph.edge_family.numpy().astype(np.int8),
            "node_id": graph.node_id.numpy().astype(np.int16)}


def build_graphs(texts: list[str], vocabulary: ViewVocabulary, *, max_tokens: int, connectivity: str, workers: int, desc: str) -> list:
    """Parallel parsing + graph construction; position i corresponds to ``texts[i]`` (None if skipped)."""
    import multiprocessing as mp
    from .common import progress
    with mp.get_context("spawn").Pool(workers, initializer=_worker_init, initargs=(vocabulary.to_dict(), max_tokens, connectivity)) as pool:
        return list(progress(pool.imap(_worker_graph, texts, chunksize=64), total=len(texts), desc=desc, unit="text"))


def to_graph(record: dict) -> Data:
    edges = record["edge_index"].shape[1]
    return Data(x=torch.from_numpy(record["x"].astype(np.float32)), edge_index=torch.from_numpy(record["edge_index"].astype(np.int64)),
                edge_type=torch.from_numpy(record["edge_type"].astype(np.int64)), edge_family=torch.from_numpy(record["edge_family"].astype(np.int64)),
                node_id=torch.from_numpy(record["node_id"].astype(np.int64)), edge_attr=torch.ones(edges, 3))


def collate(records: list, device) -> dict:
    """Compact records -> one batched graph on ``device`` (the model's single 'syntactic' input)."""
    return {"syntactic": Batch.from_data_list([to_graph(record) for record in records]).to(device)}


def info_nce(anchor: torch.Tensor, candidates: torch.Tensor, positive_index: torch.Tensor, anchor_authors: list, candidate_authors: list, temperature: float) -> torch.Tensor:
    """InfoNCE of each anchor against all candidates; other candidates by the anchor's own author are masked."""
    logits = F.normalize(anchor, dim=1) @ F.normalize(candidates, dim=1).T / temperature
    same = torch.tensor([[a == c for c in candidate_authors] for a in anchor_authors], device=logits.device)
    same[torch.arange(len(anchor_authors)), positive_index] = False
    return F.cross_entropy(logits.masked_fill(same, float("-inf")), positive_index)


def blog_triplets(author_posts: dict[str, list], count: int, seed: int) -> list[tuple]:
    """(post, other post of the author, post of a random other author) for evaluation."""
    rng, authors = random.Random(seed), sorted(a for a, posts in author_posts.items() if len(posts) >= 2)
    output = []
    for _ in range(count):
        author = rng.choice(authors)
        anchor, positive = rng.sample(author_posts[author], 2)
        other = rng.choice([a for a in authors if a != author])
        output.append((anchor, positive, rng.choice(author_posts[other])))
    return output
