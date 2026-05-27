"""GNWHybridRegressor: Full 3-phase GNW-Attention pipeline.

Architecture
============

Phase 1 — Geometry (Q and K):
  Train a GBDT ensemble on (X, y). Extract hard, one-hot leaf-membership
  vectors φ(x) for each sample. These serve as QUERIES (Q) and KEYS (K).
  The query-key similarity is the tree kernel:
    K_tree(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]
    = φ(x) · φ(x')^T / T

Phase 2 — Values (V):
  Freeze the tree geometry. Discard the default GBDT leaf scores.
  Fit a value head on the leaf features φ(x) to produce V:
    Option A: KRR —  Solve (K_tree + αI) β = y.  V = β (dual coefficients).
    Option B: MLP —  Train MLP(φ(x)) → y.        V = MLP(φ(x)).

Phase 3 — Zero-Temperature Attention Aggregation:
  Aggregate V using the tree kernel as attention weights:
    ŷ(x) = Σ_i K_tree(x, x_i) · V_i / Σ_j K_tree(x, x_j)
    = Q(x) · K(X_train)^T · V  /  sum(Q(x) · K(X_train)^T)

  This mathematically mirrors Transformer attention,
    Attention(Q, K, V) = softmax(Q K^T / √d) V,
  but with:
    • softmax → hard tree routing (zero-temperature)
    • Q/K    → one-hot leaf embeddings (learned by GBDT)
    • V      → learned via KRR or MLP refit
    • Nonlinearity front-loaded in tree splits, not back-loaded in softmax

Causal contract:
  Tabular setting — no causality constraints. All training samples
  are available as the "context" (key-value store) for each prediction.

State-cache interface:
  The training leaf indices and V values are stored as the KV-cache.
  Inference aggregates V values from the full training set per tree.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin

from .config import GNWModelConfig
from .geometry import TreeKernelGeometry
from .value_heads import (
    AbstractValueHead,
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
    LinearValueHead,
)


class GNWHybridRegressor(BaseEstimator, RegressorMixin):
    """Generalized Nadaraya-Watson Hybrid Regressor.

    A three-phase hybrid model that decouples learned geometry (Q/K)
    from value aggregation (V) using GBDT leaf-routing as a zero-temperature
    attention mechanism.

    Parameters
    ----------
    config : GNWModelConfig, optional
        Model configuration. If None, uses defaults.
    gbdt_engine : str, default='lightgbm'
        GBDT backend engine.
    gbdt_params : dict, optional
        Hyperparameters for the GBDT engine (overrides config defaults).
    value_head_type : str, default='krr'
        Type of value head: {'krr', 'mlp', 'linear', 'identity'}.
    value_head_params : dict, optional
        Parameters for the value head (overrides config defaults).
    attention_mode : str, default='efficient'
        'efficient' for sparse index-based attention,
        'naive' for dense pairwise computation.
    normalize_attention : bool, default=True
        Whether to normalize attention weights (divide by sum).
    min_cooccurrence : int, default=1
        Minimum shared leaves for non-zero attention weight.
        Higher values sparsify the attention matrix.
    random_state : int, default=42
        Random seed for reproducibility.
    verbose : bool, default=False
        Print progress information.
    """

    def __init__(
        self,
        config: Optional[GNWModelConfig] = None,
        gbdt_engine: str = "lightgbm",
        gbdt_params: Optional[Dict[str, Any]] = None,
        value_head_type: str = "krr",
        value_head_params: Optional[Dict[str, Any]] = None,
        attention_mode: str = "efficient",
        normalize_attention: bool = True,
        min_cooccurrence: int = 1,
        random_state: int = 42,
        verbose: bool = False,
    ):
        self.config = config or GNWModelConfig()
        self.gbdt_engine = gbdt_engine
        self.gbdt_params = gbdt_params
        self.value_head_type = value_head_type
        self.value_head_params = value_head_params or {}
        self.attention_mode = attention_mode
        self.normalize_attention = normalize_attention
        self.min_cooccurrence = min_cooccurrence
        self.random_state = random_state
        self.verbose = verbose

        # Internal components (set during fit)
        self.geometry_: Optional[TreeKernelGeometry] = None
        self.value_head_: Any = None
        self.leaf_index_: Optional[Dict[int, Dict[int, np.ndarray]]] = None
        self.n_trees_: int = 0
        self.n_leaves_per_tree_: Optional[np.ndarray] = None
        self.train_leaves_: Optional[np.ndarray] = None
        self.train_values_: Optional[np.ndarray] = None
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0
        self.fit_time_: float = 0.0
        self.total_leaves_: int = 0

    # ==================================================================
    # Fit — Three-Phase Pipeline
    # ==================================================================

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "GNWHybridRegressor":
        """Run the full three-phase training pipeline.

        Phase 1: Train GBDT → extract leaf indices (Q/K space)
        Phase 2: Fit value head on frozen leaf features (V space)
        Phase 3: Ready for attention aggregation at predict time

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : ndarray of shape (n_samples,)
            Target values.
        X_val : ndarray of shape (n_val, n_features), optional
            Validation data for GBDT early stopping and MLP validation.
        y_val : ndarray of shape (n_val,), optional
            Validation targets.

        Returns
        -------
        self
        """
        t_start = time.time()
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self.n_features_in_ = X_arr.shape[1]

        # Store training data for attention aggregation
        self.X_train_ = X_arr
        self.y_train_ = y_arr

        # ----------------------------------------------------------
        # Phase 1: Train GBDT and extract leaf embeddings (Q/K)
        # ----------------------------------------------------------
        if self.verbose:
            print(f"[Phase 1] Training {self.gbdt_engine} GBDT...")

        gbdt_params = self._resolve_gbdt_params()

        self.geometry_ = TreeKernelGeometry(
            engine=self.gbdt_engine,
            params=gbdt_params,
            random_state=self.random_state,
        )
        eval_set = (
            (X_val, y_val)
            if X_val is not None and y_val is not None
            else None
        )
        self.geometry_.fit(X_arr, y_arr, eval_set=eval_set)

        # Extract leaf indices for training data
        self.train_leaves_ = self.geometry_.train_leaves_  # (N, T)
        self.n_trees_ = self.geometry_.n_trees_

        # Compute per-tree leaf counts from precomputed offsets
        offsets = self.geometry_._leaf_offsets_
        self.n_leaves_per_tree_ = np.array([
            offsets[t + 1] - offsets[t] if t + 1 < self.n_trees_
            else self._estimate_last_tree_leaves() - offsets[t]
            for t in range(self.n_trees_)
        ], dtype=np.int32)
        self.total_leaves_ = int(self.n_leaves_per_tree_.sum())

        if self.verbose:
            print(f"  Trained {self.n_trees_} trees across "
                  f"{self.total_leaves_} total leaves.")
            print(f"  Leaf indices shape: {self.train_leaves_.shape}")

        # Build reverse index for efficient attention
        if self.attention_mode == "efficient":
            self.leaf_index_ = self._build_leaf_index(self.train_leaves_)

        # ----------------------------------------------------------
        # Phase 2: Learn V values
        # ----------------------------------------------------------
        if self.verbose:
            print(f"[Phase 2] Fitting {self.value_head_type} value head...")

        # Build one-hot features for value head
        if self.value_head_type in ("mlp", "linear"):
            value_features = self.geometry_.leaves_to_onehot(self.train_leaves_)
        else:
            value_features = None  # KRR uses kernel matrix directly

        if self.verbose and value_features is not None:
            print(f"  Value features shape: {value_features.shape}")

        # Build and fit value head
        self.value_head_ = self._build_value_head(value_features)
        self._fit_value_head(value_features, y_arr, X_val, y_val)

        # Compute V values for all training samples
        if self.value_head_type == "krr":
            # For KRR, V = dual coefficients (β)
            # The tree kernel is already captured in the KRR model
            if hasattr(self.value_head_, "dual_coef_"):
                self.train_values_ = self.value_head_.dual_coef_.ravel()
            else:
                # Fallback: use KRR prediction on training set
                K_train = self.geometry_.compute_tree_kernel(
                    self.train_leaves_, self.train_leaves_
                )
                self.train_values_ = self.value_head_.predict_with_kernel(K_train)
        else:
            # For MLP/Linear/Identity: V = value_head.predict(φ(X))
            if value_features is not None:
                self.train_values_ = self.value_head_.predict(value_features)
            else:
                # Shouldn't happen, but be safe
                onehot = self.geometry_.leaves_to_onehot(self.train_leaves_)
                self.train_values_ = self.value_head_.predict(onehot)

        # ----------------------------------------------------------
        # Phase 3: Ready for attention aggregation at predict time
        # ----------------------------------------------------------
        self.fit_time_ = time.time() - t_start
        if self.verbose:
            print(f"[Done] Total fit time: {self.fit_time_:.2f}s")

        return self

    def _estimate_last_tree_leaves(self) -> int:
        """Estimate the last tree's leaf upper bound for offset computation."""
        return self.geometry_._estimate_leaves_per_tree()

    def _resolve_gbdt_params(self) -> Dict[str, Any]:
        """Resolve GBDT parameters from config, with per-key overrides."""
        cfg = self.config
        if self.gbdt_params is not None:
            return self.gbdt_params

        return {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": cfg.gbdt_boosting_type,
            "num_leaves": cfg.gbdt_num_leaves,
            "max_depth": cfg.gbdt_max_depth,
            "learning_rate": cfg.gbdt_learning_rate,
            "n_estimators": cfg.gbdt_n_estimators,
            "min_child_samples": cfg.gbdt_min_child_samples,
            "subsample": cfg.gbdt_subsample,
            "colsample_bytree": cfg.gbdt_colsample_bytree,
            "reg_alpha": cfg.gbdt_reg_alpha,
            "reg_lambda": cfg.gbdt_reg_lambda,
            "verbosity": cfg.gbdt_verbosity,
            "seed": cfg.gbdt_random_state,
            **cfg.gbdt_extra_params,
        }

    # ==================================================================
    # Predict — Phase 3 Attention Aggregation
    # ==================================================================

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using attention-weighted aggregation (Phase 3).

        For KRR value head:
          ŷ(x) = K_tree(x, X_train) · β
               = Q(x) · K(X_train)^T · V
          This is mathematically equivalent to KRR prediction.

        For MLP value head:
          Option 1 (default):  ŷ(x) = MLP(φ(x)) — direct V prediction
          Option 2 (attention): ŷ(x) = Σ_i K_tree(x, x_i) · MLP(φ(x_i))
            (use predict_with_attention() for this variant)

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.train_values_ is None or self.geometry_ is None:
            raise RuntimeError("Model not fitted yet. Call .fit() first.")

        X_arr = np.asarray(X, dtype=np.float64)
        n_test = X_arr.shape[0]
        n_train = len(self.train_values_)

        # Get leaf indices for test data
        test_leaves = self.geometry_.predict_leaves(X_arr)  # (n_test, n_trees)

        if self.value_head_type == "krr":
            # KRR path: use tree kernel attention aggregation
            # ŷ_test = K_tree(test, train) @ β
            if self.attention_mode == "efficient" and self.leaf_index_ is not None:
                K_test = self._compute_efficient_kernel(
                    test_leaves, self.train_leaves_, self.leaf_index_,
                    self.n_trees_, n_train
                )
            else:
                K_test = self.geometry_.compute_tree_kernel(
                    test_leaves, self.train_leaves_
                )

            # Attention aggregation: ŷ = K_test @ β (raw kernel weights)
            # If we normalized the kernel (divide by T), we need to un-scale
            predictions = K_test @ self.train_values_  # (n_test,)

            if self.normalize_attention:
                # Normalize by row sum of kernel (NW estimator)
                row_sums = np.sum(K_test, axis=1)
                row_sums[row_sums == 0] = 1.0
                predictions = predictions / row_sums

        elif self.value_head_type == "mlp":
            # MLP path: direct V prediction
            test_features = self.geometry_.leaves_to_onehot(test_leaves)
            predictions = self.value_head_.predict(test_features)

            if hasattr(predictions, "ravel"):
                predictions = predictions.ravel()

        elif self.value_head_type == "identity":
            # Identity: V = raw training labels → use attention aggregation
            predictions = self.predict_with_attention(X_arr)

        else:
            # Linear: direct V prediction on one-hot features
            test_features = self.geometry_.leaves_to_onehot(test_leaves)
            predictions = self.value_head_.predict(test_features)
            if hasattr(predictions, "ravel"):
                predictions = predictions.ravel()

        return predictions

    def predict_with_attention(self, X: np.ndarray) -> np.ndarray:
        """Predict using explicit attention aggregation (all value head types).

        For all value head types, this computes:
          ŷ(x) = Σ_i K_tree(x, x_i) · V_i / Σ_j K_tree(x, x_j)

        For KRR, this is identical to predict().
        For MLP/Linear/Identity, this applies attention on top of the
        value head's training predictions — a useful ablation.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.train_values_ is None or self.geometry_ is None:
            raise RuntimeError("Model not fitted yet. Call .fit() first.")

        X_arr = np.asarray(X, dtype=np.float64)
        n_train = len(self.train_values_)
        test_leaves = self.geometry_.predict_leaves(X_arr)

        if self.attention_mode == "efficient" and self.leaf_index_ is not None:
            K_test = self._compute_efficient_kernel(
                test_leaves, self.train_leaves_, self.leaf_index_,
                self.n_trees_, n_train
            )
        else:
            K_test = self.geometry_.compute_tree_kernel(
                test_leaves, self.train_leaves_
            )

        predictions = K_test @ self.train_values_

        if self.normalize_attention:
            row_sums = np.sum(K_test, axis=1)
            row_sums[row_sums == 0] = 1.0
            predictions = predictions / row_sums

        return predictions

    def predict_raw_gbdt(self, X: np.ndarray) -> np.ndarray:
        """Baseline prediction using raw GBDT (no attention, no refit).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.geometry_ is None:
            raise RuntimeError("Model not fitted yet.")
        return self.geometry_.predict(X)

    def predict_direct_v(self, X: np.ndarray) -> np.ndarray:
        """Predict using only the value head (no attention aggregation).

        Ablation baseline: skip attention and use V(φ(x)) directly.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.geometry_ is None or self.value_head_ is None:
            raise RuntimeError("Model not fitted yet.")

        X_arr = np.asarray(X, dtype=np.float64)
        test_leaves = self.geometry_.predict_leaves(X_arr)

        # For KRR with precomputed kernel: compute kernel and use predict_with_kernel
        if self.value_head_type == "krr" and hasattr(self.value_head_, "predict_with_kernel"):
            K_test = self.geometry_.compute_tree_kernel(
                test_leaves, self.train_leaves_
            )
            return self.value_head_.predict_with_kernel(K_test)

        # For MLP / Linear / Identity: predict directly on one-hot features
        test_features = self.geometry_.leaves_to_onehot(test_leaves)
        return self.value_head_.predict(test_features).ravel()

    # ==================================================================
    # Internal helpers
    # ==================================================================

    def _build_leaf_index(
        self, train_leaves: np.ndarray
    ) -> Dict[int, Dict[int, np.ndarray]]:
        """Build reverse index: (tree, leaf) → list of training sample indices.

        Enables O(1) lookup of which training samples share a leaf with
        a query, avoiding O(N·T) scan per test sample.
        """
        n_train, n_trees = train_leaves.shape
        leaf_index: Dict[int, Dict[int, np.ndarray]] = {}

        for t in range(n_trees):
            leaf_to_samples: Dict[int, list] = {}
            leaves_t = train_leaves[:, t]
            for i in range(n_train):
                leaf = int(leaves_t[i])
                if leaf not in leaf_to_samples:
                    leaf_to_samples[leaf] = []
                leaf_to_samples[leaf].append(i)

            leaf_index[t] = {
                leaf: np.array(indices, dtype=np.int32)
                for leaf, indices in leaf_to_samples.items()
            }

        return leaf_index

    def _compute_efficient_kernel(
        self,
        test_leaves: np.ndarray,
        train_leaves: np.ndarray,
        leaf_index: Dict[int, Dict[int, np.ndarray]],
        n_trees: int,
        n_train: int,
    ) -> np.ndarray:
        """Compute tree kernel efficiently using the reverse leaf index.

        For each test sample, only training samples that co-occur in
        the same leaf for any tree receive non-zero weight.
        """
        n_test = test_leaves.shape[0]
        # Use a dense accumulator (n_test × n_train) — for very large N,
        # switch to sparse COO format
        kernel = np.zeros((n_test, n_train), dtype=np.float64)

        for i in range(n_test):
            seen: Dict[int, int] = {}
            for t in range(n_trees):
                leaf = int(test_leaves[i, t])
                tree_map = leaf_index.get(t, {})
                if leaf in tree_map:
                    for j in tree_map[leaf]:
                        seen[j] = seen.get(j, 0) + 1

            for j, count in seen.items():
                if count >= self.min_cooccurrence:
                    kernel[i, j] = float(count)

        return kernel / float(n_trees)

    def _build_value_head(
        self, value_features: Optional[np.ndarray] = None
    ) -> Any:
        """Instantiate the appropriate value head from config."""
        cfg = self.config
        vhp = dict(self.value_head_params)

        if self.value_head_type == "krr":
            return KRRValueHead(
                alpha=vhp.pop("alpha", cfg.krr_alpha),
                kernel=vhp.pop("kernel", cfg.krr_kernel),
            )
        elif self.value_head_type == "mlp":
            input_dim = (
                value_features.shape[1]
                if value_features is not None
                else self.total_leaves_
            )
            return MLPValueHead(
                input_dim=input_dim,
                hidden_dims=vhp.pop("hidden_dims", cfg.mlp_hidden_dims),
                activation=vhp.pop("activation", cfg.mlp_activation),
                learning_rate=vhp.pop("learning_rate", cfg.mlp_learning_rate),
                epochs=vhp.pop("epochs", cfg.mlp_epochs),
                batch_size=vhp.pop("batch_size", cfg.mlp_batch_size),
                weight_decay=vhp.pop("weight_decay", cfg.mlp_weight_decay),
                dropout=vhp.pop("dropout", cfg.mlp_dropout),
                patience=vhp.pop("patience", cfg.mlp_patience),
                lr_scheduler=vhp.pop("lr_scheduler", cfg.mlp_lr_scheduler),
                grad_clip_norm=vhp.pop("grad_clip_norm", cfg.mlp_grad_clip_norm),
                device=vhp.pop("device", cfg.device),
                verbose=vhp.pop("verbose", self.verbose),
                random_state=self.random_state,
            )
        elif self.value_head_type == "linear":
            return LinearValueHead(alpha=vhp.pop("alpha", 1.0))
        elif self.value_head_type == "identity":
            return IdentityValueHead()
        else:
            raise ValueError(f"Unknown value_head_type: {self.value_head_type}")

    def _fit_value_head(
        self,
        value_features: Optional[np.ndarray],
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> None:
        """Fit the value head, dispatching on type."""
        if self.value_head_type == "krr":
            # Compute tree kernel matrix for KRR
            K_train = self.geometry_.compute_tree_kernel(
                self.train_leaves_, self.train_leaves_
            )
            self.value_head_.fit(value_features, y, kernel_matrix=K_train)

        elif self.value_head_type == "mlp":
            if value_features is None:
                onehot = self.geometry_.leaves_to_onehot(self.train_leaves_)
            else:
                onehot = value_features

            # Compute validation features if available
            val_features = None
            if X_val is not None and y_val is not None:
                val_leaves = self.geometry_.predict_leaves(
                    np.asarray(X_val, dtype=np.float64)
                )
                val_features = self.geometry_.leaves_to_onehot(val_leaves)

            self.value_head_.fit(onehot, y, X_val=val_features, y_val=y_val)

        else:
            # Linear/Identity: fit on one-hot features
            if value_features is None:
                onehot = self.geometry_.leaves_to_onehot(self.train_leaves_)
            else:
                onehot = value_features
            self.value_head_.fit(onehot, y)

    # ==================================================================
    # Diagnostics
    # ==================================================================

    def get_attention_stats(self, X: np.ndarray) -> Dict[str, float]:
        """Compute statistics about attention weight distribution.

        Useful for diagnosing attention concentration and effective
        neighborhood size.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        stats : dict
            Dictionary with keys:
            - mean_nonzero_weights: average non-zero attentions per query
            - std_nonzero_weights: std of non-zero counts
            - min_nonzero: minimum non-zero count
            - max_nonzero: maximum non-zero count
            - mean_weight_sum: average sum of attention weights
            - pct_dense: percentage of kernel matrix that is non-zero
            - n_test, n_train
        """
        if self.train_leaves_ is None or self.geometry_ is None:
            raise RuntimeError("Model not fitted yet.")

        X_arr = np.asarray(X, dtype=np.float64)
        test_leaves = self.geometry_.predict_leaves(X_arr)

        if self.attention_mode == "efficient" and self.leaf_index_ is not None:
            weights = self._compute_efficient_kernel(
                test_leaves, self.train_leaves_, self.leaf_index_,
                self.n_trees_, len(self.train_values_),
            )
        else:
            weights = self.geometry_.compute_tree_kernel(
                test_leaves, self.train_leaves_
            )

        nonzero_counts = np.count_nonzero(weights, axis=1)
        row_sums = np.sum(weights, axis=1)

        return {
            "mean_nonzero_weights": float(np.mean(nonzero_counts)),
            "std_nonzero_weights": float(np.std(nonzero_counts)),
            "min_nonzero": int(np.min(nonzero_counts)),
            "max_nonzero": int(np.max(nonzero_counts)),
            "mean_weight_sum": float(np.mean(row_sums)),
            "pct_dense": float(np.mean(weights > 0) * 100),
            "n_test": int(X_arr.shape[0]),
            "n_train": int(len(self.train_values_)),
        }

    def get_feature_importance(self) -> np.ndarray:
        """Return GBDT feature importances (gain-based)."""
        if self.geometry_ is None:
            raise RuntimeError("Model not fitted yet.")
        return self.geometry_.get_feature_importance()
