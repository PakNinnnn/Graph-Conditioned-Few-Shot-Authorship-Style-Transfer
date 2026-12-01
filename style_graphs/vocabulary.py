"""Node / edge label vocabulary of a graph view (fitted on training authors only)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

UNKNOWN_NODE = "<UNK_NODE>"


UNKNOWN_EDGE = "<UNK_EDGE>"


@dataclass(frozen=True)
class ViewVocabulary:
    """A graph-view-specific vocabulary fitted on optimizer-training authors."""

    node_labels: tuple[str, ...]
    edge_labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.node_labels or self.node_labels[0] != UNKNOWN_NODE:
            raise ValueError("node vocabulary must start with <UNK_NODE>")
        if not self.edge_labels or self.edge_labels[0] != UNKNOWN_EDGE:
            raise ValueError("edge vocabulary must start with <UNK_EDGE>")

    def to_dict(self) -> dict[str, list[str]]:
        value = asdict(self)
        return {key: list(labels) for key, labels in value.items()}

    @classmethod
    def from_dict(cls, value: Mapping[str, list[str]]) -> "ViewVocabulary":
        return cls(tuple(value["node_labels"]), tuple(value["edge_labels"]))
