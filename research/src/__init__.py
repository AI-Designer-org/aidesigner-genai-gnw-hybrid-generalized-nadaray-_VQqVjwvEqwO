"""
Generalized Nadaraya-Watson (GNW) Hybrid Model.

Decouples learned geometry (GBDT) from value aggregation (KRR/MLP)
in a zero-temperature Q·K·V attention mechanism.

Components
----------
tree_geometry  : GBDT ensemble → hard-routed one-hot leaf embeddings (Q, K)
value_heads   : KRR or MLP heads fit on leaf embeddings → values (V)
gnw_model     : End-to-end GNW pipeline with attention aggregation
utils         : Synthetic data generation, evaluation, plotting
"""

from .tree_geometry import TreeGeometry
from .value_heads import KRRValueHead, MLPValueHead, IdentityValueHead
from .gnw_model import GNWModel

__all__ = [
    "TreeGeometry",
    "KRRValueHead",
    "MLPValueHead",
    "IdentityValueHead",
    "GNWModel",
]
