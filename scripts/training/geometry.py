"""Embedding-geometry diagnostics reported with every encoder."""
import numpy as np
import torch
from torch.nn import functional as F


def geometry(v, authors, seed=20261117):
    v = F.normalize(v.double(), dim=1)
    a = np.array(authors)
    sims = (v @ v.T).numpy()
    iu = np.triu_indices(len(a), 1)
    same = a[iu[0]] == a[iu[1]]
    s, d = sims[iu][same], sims[iu][~same]
    d = np.random.default_rng(seed).choice(d, 5000, replace=False)
    sv = torch.linalg.svdvals(v - v.mean(0)); p = sv ** 2 / (sv ** 2).sum()
    return {"same_author_mean_cos": float(s.mean()), "different_author_mean_cos": float(d.mean()),
            "same_vs_different_auc": float((s[:, None] > d[None, :]).mean()),
            "effective_rank": float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))}
