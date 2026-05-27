"""GNW-Hybrid: Generalized Nadaraya-Watson Hybrid Regressor.

A hybrid ML architecture that decouples learned geometry (Q/K) from value
aggregation (V) using GBDT leaf-routing as a zero-temperature attention
mechanism.

Pipeline:
  Phase 1 — Geometry (Q/K): Train GBDT, extract one-hot leaf-membership vectors
  Phase 2 — Values (V):      Freeze tree geometry, fit KRR/MLP on leaf features
  Phase 3 — Aggregation:     Zero-temperature Q·K·V attention via tree kernel
"""

from .config import GNWModelConfig
from .geometry import TreeKernelGeometry
from .value_heads import (
    AbstractValueHead,
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
    LinearValueHead,
)
from .model import GNWHybridRegressor
from .diagnostics import architecture_diagnostics, region_bias_diagnostic
from .baselines import (
    train_gbdt_baseline,
    train_krr_baseline,
    train_mlp_baseline,
    train_direct_v_baseline,
)
from .utils import (
    regression_metrics,
    classification_metrics,
    train_val_test_split,
    ResultsTracker,
    make_smooth_regression,
    make_step_regression,
    make_interaction_regression,
    make_mixed_regression,
    count_params,
)

__all__ = [
    "GNWModelConfig",
    "TreeKernelGeometry",
    "AbstractValueHead",
    "KRRValueHead",
    "MLPValueHead",
    "IdentityValueHead",
    "LinearValueHead",
    "GNWHybridRegressor",
    "architecture_diagnostics",
    "region_bias_diagnostic",
    "train_gbdt_baseline",
    "train_krr_baseline",
    "train_mlp_baseline",
    "train_direct_v_baseline",
    "regression_metrics",
    "classification_metrics",
    "train_val_test_split",
    "ResultsTracker",
    "make_smooth_regression",
    "make_step_regression",
    "make_interaction_regression",
    "make_mixed_regression",
    "count_params",
]
