"""Model configuration for the GNW-Hybrid architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class GNWModelConfig:
    """Configuration for the GNW-Hybrid (Generalized Nadaraya-Watson) model.

    Controls all three phases of the pipeline:
      Phase 1 — GBDT geometry extraction (Q/K)
      Phase 2 — Value head fitting (V)
      Phase 3 — Zero-temperature attention aggregation
    """

    # ─── Domain ──────────────────────────────────────────────────────
    task: str = "regression"                      # "regression" | "classification"
    n_classes: int = 1                            # >1 for classification

    # ─── Phase 1: GBDT Geometry (Q/K) ────────────────────────────────
    gbdt_n_estimators: int = 200
    gbdt_num_leaves: int = 31
    gbdt_max_depth: int = -1                      # -1 = unlimited (bounded by num_leaves)
    gbdt_learning_rate: float = 0.1
    gbdt_min_child_samples: int = 20
    gbdt_subsample: float = 0.8
    gbdt_colsample_bytree: float = 0.8
    gbdt_reg_alpha: float = 0.0
    gbdt_reg_lambda: float = 1.0                  # L2 on leaf scores for stable geometry
    gbdt_boosting_type: str = "gbdt"              # "gbdt" | "dart" | "goss"
    gbdt_random_state: int = 42
    gbdt_verbosity: int = -1
    gbdt_early_stopping_rounds: int = 0
    gbdt_extra_params: Dict = field(default_factory=dict)

    # ─── Leaf Representation ─────────────────────────────────────────
    leaf_representation: str = "onehot"           # "onehot" | "leaf_idx"

    # ─── Phase 2a: KRR Value Head ────────────────────────────────────
    value_head: str = "krr"                       # "krr" | "mlp" | "linear" | "identity"
    krr_alpha: float = 1.0                        # ridge regularization
    krr_kernel: str = "precomputed"               # tree kernel is precomputed
    krr_gamma: Optional[float] = None             # unused when kernel="precomputed"

    # ─── Phase 2b: MLP Value Head ────────────────────────────────────
    mlp_hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    mlp_activation: str = "relu"                  # "relu" | "gelu" | "tanh"
    mlp_learning_rate: float = 0.001
    mlp_epochs: int = 200
    mlp_batch_size: int = 64
    mlp_weight_decay: float = 0.0001
    mlp_validation_split: float = 0.1
    mlp_patience: int = 20
    mlp_dropout: float = 0.1
    mlp_optimizer: str = "adamw"                  # "adamw" | "adam" | "sgd"
    mlp_lr_scheduler: str = "cosine"              # "cosine" | "plateau" | "none"
    mlp_grad_clip_norm: float = 1.0

    # ─── Phase 3: Attention Aggregation ──────────────────────────────
    temperature: float = 0.0                      # 0.0 = hard tree routing (no softmax)
                                                  # >0.0 = experimental softmax temperature
    normalize_kernel: bool = True                 # divide tree kernel by n_trees
    attention_normalization: str = "kernel"       # "kernel" | "softmax" (if temp>0)

    # ─── Hardware / Training ─────────────────────────────────────────
    device: str = "cpu"                           # "cpu" | "cuda"
    dtype: str = "float64"                        # KRR solve is precision-sensitive

    # ─── Derived (filled after fit) ──────────────────────────────────
    n_trees_: int = 0                             # filled after GBDT fit
    total_leaves_: int = 0                        # sum of leaves across all trees
    n_training_samples_: int = 0
    n_features_: int = 0

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if self.value_head not in ("krr", "mlp", "linear", "identity"):
            raise ValueError(
                f"value_head must be 'krr', 'mlp', 'linear', or 'identity', "
                f"got {self.value_head}"
            )
        if self.temperature < 0.0:
            raise ValueError(
                f"temperature must be >= 0, got {self.temperature}"
            )
        if self.task not in ("regression", "classification"):
            raise ValueError(
                f"task must be 'regression' or 'classification', got {self.task}"
            )
