"""Shared PAN20 helpers: parsed story shards and trained chunk encoders."""
from __future__ import annotations

import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "artifacts/style_transfer_v1/pan20_v1"
N_TYPES = 224


def load_split(split, tokens=400):
    """List of stories {author, sha, fandom, words, chunks: [lexical graph records]} of one split, in shard order.
    tokens: chunk length (400 = data/shards; 800 = data/shards_t800, wave P2b B3)."""
    stories = []
    for s in sorted((P / ("data/shards" if tokens == 400 else f"data/shards_t{tokens}")).glob(f"{split}_*.pt")):
        stories += torch.load(s, map_location="cpu", weights_only=False)["stories"]
    return stories


def load_protocol():
    return json.loads((P / "protocol/retrieval.json").read_text()), set(json.loads((P / "protocol/cross_fandom_track.json").read_text())["episodes"])


def load_encoder(run, device):
    """Trained PAN chunk encoder -> (model, prep(chunk record) -> Data, saved results)."""
    from style_transfer_v1.relational_encoder_v2 import CharHasher, RelationalStyleEncoderV2
    import longtext                                   # P2b runs need annotated stories (longtext.annotate) before prep
    ck = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    a, words = ck["args"], ck["words"]
    labels = torch.load(ROOT / "artifacts/style_transfer_v1/encoder_q_v1/data/lexical_graphs_p32.pt", map_location="cpu",
                        weights_only=False)["vocabulary"]["edge_labels"]
    ft = torch.load(P / "data/fasttext_table.pt", map_location="cpu", weights_only=False) if "ft" in a["lexical"].split("+") else None
    edges = sorted(a["edges"]) if a["mixer"] == "graph" else []
    lt_kwargs, model_edges = longtext.model_kwargs(longtext.options(a), edges)
    model = RelationalStyleEncoderV2(N_TYPES, len(labels), [l.startswith("dep:") for l in labels], word_vocab=len(words) + 2, lexical=a["lexical"],
                                     edges=model_edges, message="endpoint", ft_vectors=ft["vectors"] if ft else None, readout="edge",
                                     layers=a["layers"], hidden=a["hidden"], syntax=(), mixer=a["mixer"],
                                     pos_init=a["pos_init"] if a["mixer"] != "graph" else "normal", **lt_kwargs).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    chars = CharHasher()
    prep = longtext.make_prep(a, words, chars, labels, ft)
    results = json.loads((Path(run) / "results.json").read_text())
    return model, prep, results
