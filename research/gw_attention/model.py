"""GNW-Attention Model: Generalized Nadaraya-Watson Attention via Tree-Routed QKV.

This module implements the full three-phase pipeline:

Phase 1 — Geometry (Q/K):
    Train a GBDT ensemble. Extract one-hot leaf-membership vectors per
    sample. These serve as both queries (Q) and keys (K). The query-key
    similarity is the number of shared leaves (tree kernel).

Phase 2 — Values (V):
    Freeze the tree geometry. Discard GBDT default leaf scores. Fit a
    KRR or MLP value head on the leaf embeddings to produce learned V.

Phase 3 — Attention Aggregation:
    For each query, compute attention weights via the tree kernel
    (zero-temperature: no softmax), then aggregate the V values.
    pred(x) = Σᵢ K_tree(Q(x), K(xᵢ)) · V(xᵢ) / Σⱼ K_tree(Q(x), K(xⱼ))

This mirrors the Transformer attention mechanism but with:
    - Hard (zero-temperature) routing instead of softmax
    - Nonlinearity front-loaded in the tree routing, not back-loaded
    - Decoupled geometry (Q/K) and value (V) learning
"""

from __future__ import annotations

import numpy as np
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from .gbdt import LeafExtractor
from .kernel import (
    build_leaf_index,
    compute_leaf_cooccurrence,
    efficient_attention_weights,
    aggregate_values,
)
from .value_head import KRRValueHead, MLPValueHead, IdentityValueHead, LinearValueHead


class GNBAttentionModel:
    """Generalized Nadaraya-Watson Attention Model.

    Parameters
    ----------
    gbdt_engine : str, default='lightgbm'
        GBDT backend engine.
    gbdt_params : dict, optional
        Hyperparameters for the GBDT engine.
    value_head_type : str, default='krr'
        Type of value head: {'krr', 'mlp', 'linear', 'identity'}.
    value_head_params : dict, optional
        Parameters for the value head.
    attention_mode : str, default='efficient'
        'efficient' for sparse index-based, 'naive' for dense pairwise.
    normalize_attention : bool, default=True
        Whether to normalize attention weights (divide by sum).
    min_cooccurrence : int, default=1
        Minimum shared leaves for non-zero attention weight.
    random_state : int, default=42
        Random seed.
    verbose : bool, default=False
        Print progress information.
    """

    def __init__(
        self,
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
        self.gbdt_engine = gbdt_engine
        self.gbdt_params = gbdt_params
        self.value_head_type = value_head_type
        self.value_head_params = value_head_params or {}
        self.attention_mode = attention_mode
        self.normalize_attention = normalize_attention
        self.min_cooccurrence = min_cooccurrence
        self.random_state = random_state
        self.verbose = verbose

        # Components (set during fit)
        self.leaf_extractor_: Optional[LeafExtractor] = None
        self.value_head_: Any = None
        self.leaf_index_: Optional[Dict[int, Dict[int, np.ndarray]]] = None
        self.n_trees_: int = 0
        self.train_leaves_: Optional[np.ndarray] = None
        self.train_values_: Optional[np.ndarray] = None
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.n_features_in_: int = 0
        self.fit_time_: float = 0.0
        self._value_features_: Optional[np.ndarray] = None

    # ==================================================================
    # Fit
    # ==================================================================

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "GNAttentionModel":
        """Run the full three-phase training pipeline.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : ndarray of shape (n_samples,)
            Target values.
        X_val : ndarray, optional
            Validation data for GBDT early stopping.
        y_val : ndarray, optional
            Validation targets.

        Returns
        -------
        self
        """
        t_start = time.time()
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.n_features_in_ = X.shape[1]

        # Store training data for attention aggregation
        self.X_train_ = X
        self.y_train_ = y

        # ----------------------------------------------------------
        # Phase 1: Train GBDT and extract leaf embeddings (Q/K)
        # ----------------------------------------------------------
        if self.verbose:
            print(f"[Phase 1] Training {self.gbdt_engine} GBDT...")

        self.leaf_extractor_ = LeafExtractor(
            engine=self.gbdt_engine,
            params=self.gbdt_params,
            random_state=self.random_state,
        )
        eval_set = (X_val, y_val) if X_val is not None and y_val is not None else None
        self.leaf_extractor_.fit(X, y, eval_set=eval_set)

        # Extract leaf indices for training data
        self.train_leaves_ = self.leaf_extractor_.predict_leaves(X)
        self.n_trees_ = self.leaf_extractor_.n_trees_

        if self.verbose:
            print(f"  Trained {self.n_trees_} trees.")
            print(f"  Leaf indices shape: {self.train_leaves_.shape}")

        # Build reverse index for efficient attention
        if self.attention_mode == "efficient":
            self.leaf_index_, _ = build_leaf_index(self.train_leaves_)

        # ----------------------------------------------------------
        # Phase 2: Learn V values
        # ----------------------------------------------------------
        if self.verbose:
            print(f"[Phase 2] Fitting {self.value_head_type} value head...")

        # Build features for value head
        self._value_features_ = self._build_value_features(self.train_leaves_)
        if self.verbose:
            print(f"  Value features shape: {self._value_features_.shape}")

        # Build value head
        self.value_head_ = self._build_value_head()
        val_data = (X_val, y_val) if X_val is not None else None
        self._fit_value_head(self._value_features_, y, val_data=val_data)

        # Compute V values for all training samples
        self.train_values_ = self.value_head_.predict(self._value_features_)

        # ----------------------------------------------------------
        # Phase 3: (Ready for attention aggregation at predict time)
        # ----------------------------------------------------------
        self.fit_time_ = time.time() - t_start
        if self.verbose:
            print(f"[Done] Total fit time: {self.fit_time_:.2f}s")

        return self

    # ==================================================================
    # Predict
    # ==================================================================

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using attention-weighted aggregation (Phase 3).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Test data.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.train_values_ is None or self.leaf_extractor_ is None:
            raise RuntimeError("Model not fitted yet. Call .fit() first.")

        X = np.asarray(X, dtype=np.float64)
        n_test = X.shape[0]
        n_train = len(self.train_values_)

        # Get leaf indices for test data
        test_leaves = self.leaf_extractor_.predict_leaves(X)

        # Compute attention weights
        if self.attention_mode == "efficient" and self.leaf_index_ is not None:
            weights = efficient_attention_weights(
                test_leaves=test_leaves,
                leaf_index=self.leaf_index_,
                n_trees=self.n_trees_,
                n_train=n_train,
                normalize=False,
                min_cooccurrence=self.min_cooccurrence,
            )
        else:
            if self.train_leaves_ is None:
                raise RuntimeError("Train leaves not available for naive attention.")
            weights = compute_leaf_cooccurrence(
                train_leaves=self.train_leaves_,
                test_leaves=test_leaves,
            )

        # Aggregate V values via attention
        predictions = aggregate_values(
            weights=weights,
            values=self.train_values_,
            normalize=self.normalize_attention,
        )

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
        if self.leaf_extractor_ is None:
            raise RuntimeError("Model not fitted yet.")
        return self.leaf_extractor_.predict(X)

    def predict_direct_v(self, X: np.ndarray) -> np.ndarray:
        """Predict using only the value head (no attention aggregation).

        This is the ablation baseline: what if we skip attention and
        just use the value head directly?

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.leaf_extractor_ is None or self.value_head_ is None:
            raise RuntimeError("Model not fitted yet.")

        test_leaves = self.leaf_extractor_.predict_leaves(X)
        test_features = self._build_value_features(test_leaves)
        return self.value_head_.predict(test_features)

    # ==================================================================
    # Internal helpers
    # ==================================================================

    def _build_value_features(self, leaf_indices: np.ndarray) -> np.ndarray:
        """Build features for the value head from leaf indices.

        Uses one-hot encoding via the LeafExtractor's offset system.
        For large feature spaces, this produces a dense representation.
        """
        return self.leaf_extractor_.leaves_to_onehot(leaf_indices)

    def _build_value_head(self) -> Any:
        """Instantiate the appropriate value head."""
        vhp = dict(self.value_head_params)  # copy

        if self.value_head_type == "krr":
            return KRRValueHead(
                alpha=vhp.pop("alpha", 1.0),
                kernel=vhp.pop("kernel", "rbf"),
                gamma=vhp.pop("gamma", None),
                degree=vhp.pop("degree", 3),
                coef0=vhp.pop("coef0", 1),
            )
        elif self.value_head_type == "mlp":
            if self._value_features_ is not None:
                input_dim = self._value_features_.shape[1]
            else:
                input_dim = vhp.pop("input_dim", 100)
            return MLPValueHead(
                input_dim=input_dim,
                hidden_dims=vhp.pop("hidden_dims", [64, 32]),
                activation=vhp.pop("activation", "relu"),
                learning_rate=vhp.pop("learning_rate", 1e-3),
                epochs=vhp.pop("epochs", 200),
                batch_size=vhp.pop("batch_size", 256),
                weight_decay=vhp.pop("weight_decay", 1e-4),
                dropout=vhp.pop("dropout", 0.0),
                use_batch_norm=vhp.pop("use_batch_norm", True),
                device=vhp.pop("device", "cpu"),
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
        X: np.ndarray,
        y: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        """Fit the value head, with validation if available."""
        if isinstance(self.value_head_, MLPValueHead):
            Xv, yv = val_data if val_data is not None else (None, None)
            self.value_head_.fit(X, y, X_val=Xv, y_val=yv)
        else:
            self.value_head_.fit(X, y)

    # ==================================================================
    # Diagnostics
    # ==================================================================

    def get_attention_stats(self, X: np.ndarray) -> Dict[str, float]:
        """Compute statistics about attention weight distribution.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input samples.

        Returns
        -------
        stats : dict
            Dictionary of attention statistics.
        """
        if self.train_leaves_ is None or self.leaf_extractor_ is None:
            raise RuntimeError("Model not fitted yet.")

        test_leaves = self.leaf_extractor_.predict_leaves(X)

        if self.attention_mode == "efficient" and self.leaf_index_ is not None:
            weights = efficient_attention_weights(
                test_leaves=test_leaves,
                leaf_index=self.leaf_index_,
                n_trees=self.n_trees_,
                n_train=len(self.train_values_),
                normalize=False,
                min_cooccurrence=self.min_cooccurrence,
            )
        else:
            weights = compute_leaf_cooccurrence(
                train_leaves=self.train_leaves_,
                test_leaves=test_leaves,
            )

        if hasattr(weights, "toarray"):
            dense = weights.toarray()
        else:
            dense = np.asarray(weights)

        nonzero_counts = np.count_nonzero(dense, axis=1)
        row_sums = np.sum(dense, axis=1)

        return {
            "mean_nonzero_weights": float(np.mean(nonzero_counts)),
            "std_nonzero_weights": float(np.std(nonzero_counts)),
            "min_nonzero": int(np.min(nonzero_counts)),
            "max_nonzero": int(np.max(nonzero_counts)),
            "mean_weight_sum": float(np.mean(row_sums)),
            "pct_dense": float(np.mean(dense > 0) * 100),
            "n_test": int(X.shape[0]),
            "n_train": int(len(self.train_values_)),
        }

    def get_feature_importance(self) -> np.ndarray:
        """Return GBDT feature importance."""
        if self.leaf_extractor_ is None:
            raise RuntimeError("Model not fitted yet.")
        return self.leaf_extractor_.get_feature_importance()
