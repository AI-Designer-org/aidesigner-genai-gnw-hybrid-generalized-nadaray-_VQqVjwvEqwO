"""GNW-Attention: Generalized Nadaraya-Watson Attention via Tree-Routed QKV.

A hybrid ML architecture that decouples learned geometry (Q/K) from value
aggregation (V) using GBDT leaf-routing as a zero-temperature attention
mechanism.
"""

from .model import GNBAttentionModel
from .gbdt import LeafExtractor
from .kernel import (
    compute_leaf_cooccurrence,
    build_leaf_index,
    efficient_attention_weights,
    aggregate_values,
)
from .value_head import KRRValueHead, MLPValueHead

__all__ = [
    "GNAttentionModel",
    "LeafExtractor",
    "KRRValueHead",
    "MLPValueHead",
    "compute_leaf_cooccurrence",
    "build_leaf_index",
    "efficient_attention_weights",
    "aggregate_values",
]
