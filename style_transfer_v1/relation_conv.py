"""Weighted relational graph convolution (used by the relation-gate layer of the relational encoder)."""
from __future__ import annotations

import torch
from torch import nn

class WeightedGCNConv(nn.Module):
    """Directed scalar-weighted GCN; relation labels are intentionally ignored."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.neighbor_linear = nn.Linear(input_dim, output_dim, bias=False)
        self.self_linear = nn.Linear(input_dim, output_dim)

    def forward(self, x, edge_index, edge_weight):
        output = self.self_linear(x)
        if edge_index.numel() == 0:
            return output
        source, target = edge_index
        out_degree = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        in_degree = torch.zeros_like(out_degree)
        out_degree.index_add_(0, source, edge_weight)
        in_degree.index_add_(0, target, edge_weight)
        normalization = edge_weight / torch.sqrt(
            out_degree[source].clamp_min(1e-8)
            * in_degree[target].clamp_min(1e-8)
        )
        messages = self.neighbor_linear(x[source]) * normalization.unsqueeze(1)
        aggregate = torch.zeros_like(output)
        aggregate.index_add_(0, target, messages)
        return output + aggregate


class RelationConv(WeightedGCNConv):
    """Low-rank relation-dependent channel gates on weighted messages.

    Avoids one dense hidden-by-hidden matrix per dependency label. Original
    directed degree normalization matches WeightedGCNConv exactly.
    """
    def __init__(self, input_dim, output_dim, relations, rank=8):
        super().__init__(input_dim, output_dim)
        self.relation_embedding = nn.Embedding(relations, rank, padding_idx=0)
        self.relation_gate = nn.Linear(rank, output_dim, bias=False)

    def forward(self, x, graph, learned=None, blend=None):
        result = self.self_linear(x)
        transformed = self.neighbor_linear(x)
        source, target = graph.edge_index
        weight = graph.edge_attr[:, 0]
        out_degree, in_degree = x.new_zeros(x.shape[0]), x.new_zeros(x.shape[0])
        out_degree.index_add_(0, source, weight)
        in_degree.index_add_(0, target, weight)
        normalized = weight / (out_degree[source].clamp_min(1e-8) * in_degree[target].clamp_min(1e-8)).sqrt()
        gates = 1 + torch.tanh(self.relation_gate(self.relation_embedding(graph.edge_type)))
        messages = transformed[source] * gates * normalized[:, None]
        if learned is not None:
            # A graph without candidate edges retains its prior (e.g. singleton).
            has_edges = x.new_zeros(x.shape[0])
            has_edges.index_fill_(0, learned[0][1].unique(), 1)
            messages = messages * (1 - blend * has_edges[target, None])
        result.index_add_(0, target, messages)
        if learned is not None and learned[0].numel():
            (source, target), values = learned
            result.index_add_(0, target, blend * transformed[source] * values[:, None])
        return result
