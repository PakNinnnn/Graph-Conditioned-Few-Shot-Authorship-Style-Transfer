"""Graph-conditioned few-shot authorship style transfer (generation stage, v1).

This package is additive: it imports from :mod:`style_graphs` read-only and
writes exclusively under ``artifacts/style_transfer_v1/``.  Earlier GNN
experiments, splits, caches and checkpoints are never modified.
"""

PACKAGE_VERSION = "style_transfer_v1.0"
