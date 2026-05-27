"""Tree kernel geometry: GBDT-based Q/K extraction for GNW attention.

Phase 1 of the GNW-Hybrid pipeline:

  1. Train a LightGBM GBDT ensemble on (X, y)
  2. Extract per-sample, per-tree leaf indices →  leaf_idx of shape (N, T)
  3. Build sparse one-hot embeddings φ(X) of shape (N, L),  L = Σ num_leaves_t
  4. Compute the tree kernel:  K(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]

These leaf embeddings serve as both QUERIES (Q) and KEYS (K) in the
zero-temperature attention mechanism:
  Q(x) = φ(x)  ∈ {0,1}^L
  K(x) = φ(x)  ∈ {0,1}^L
  Q·K^T = φ(x) · φ(x')^T  =  number of shared leaves = T · K_tree(x, x')
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, RegressorMixin


class TreeKernelGeometry(BaseEstimator, RegressorMixin):
    """Train a GBDT and extract the tree kernel geometry (Q/K space).

    After fitting, each input sample maps to a leaf index in each tree.
    The collection across all trees forms a sparse binary feature vector
    (one-hot per tree) that serves as the Q/K embedding.

    Parameters
    ----------
    engine : str
        GBDT backend. One of {'lightgbm', 'xgboost', 'sklearn'}.
    params : dict, optional
        Hyperparameters for the GBDT engine.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        engine: str = "lightgbm",
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.engine = engine
        self.params = params or self._default_params(engine)
        self.random_state = random_state

        # Filled during fit
        self.model: Any = None
        self.n_trees_: int = 0
        self.n_features_in_: int = 0
        self._leaf_offsets_: Optional[np.ndarray] = None
        self.train_leaves_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Default hyperparameters per engine
    # ------------------------------------------------------------------
    @staticmethod
    def _default_params(engine: str) -> Dict[str, Any]:
        if engine == "lightgbm":
            return {
                "objective": "regression",
                "metric": "rmse",
                "boosting_type": "gbdt",
                "num_leaves": 31,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "min_child_samples": 20,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.0,
                "reg_lambda": 0.0,
                "verbosity": -1,
                "seed": 42,
            }
        elif engine == "xgboost":
            return {
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "max_depth": 6,
                "learning_rate": 0.1,
                "n_estimators": 100,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
                "verbosity": 0,
                "seed": 42,
            }
        elif engine == "sklearn":
            return {
                "criterion": "friedman_mse",
                "max_depth": 6,
                "n_estimators": 100,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "min_samples_split": 20,
                "random_state": 42,
            }
        else:
            raise ValueError(
                f"Unknown engine: {engine}. Use 'lightgbm', 'xgboost', or 'sklearn'."
            )

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "TreeKernelGeometry":
        """Train the GBDT ensemble and extract leaf geometry.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.
        y : ndarray of shape (n_samples,)
            Target values.
        eval_set : tuple (X_val, y_val), optional
            Validation set for early stopping.

        Returns
        -------
        self
        """
        self.n_features_in_ = X.shape[1]
        X_arr, y_arr = self._validate_data(X, y)

        if self.engine == "lightgbm":
            self._fit_lightgbm(X_arr, y_arr, eval_set)
        elif self.engine == "xgboost":
            self._fit_xgboost(X_arr, y_arr, eval_set)
        elif self.engine == "sklearn":
            self._fit_sklearn(X_arr, y_arr, eval_set)
        else:
            raise ValueError(f"Unknown engine: {self.engine}")

        # Extract training leaf indices
        self.train_leaves_ = self.predict_leaves(X_arr)

        # Precompute one-hot offsets
        self._compute_leaf_offsets()
        return self

    def _fit_lightgbm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        import lightgbm as lgb

        train_data = lgb.Dataset(X, y)
        valid_sets, valid_names = [train_data], ["train"]
        if eval_set is not None:
            valid_sets.append(lgb.Dataset(eval_set[0], eval_set[1]))
            valid_names.append("eval")

        params = {**self.params, "seed": self.random_state}
        if "n_estimators" in params:
            n_rounds = params.pop("n_estimators")
        else:
            n_rounds = 100

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=n_rounds,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=([lgb.early_stopping(50)] if eval_set is not None else None),
        )
        self.n_trees_ = self.model.num_trees()

    def _fit_xgboost(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        import xgboost as xgb

        params = {**self.params, "seed": self.random_state}
        n_rounds = params.pop("n_estimators", 100)

        evals = [(X, y, "train")]
        if eval_set is not None:
            evals.append((eval_set[0], eval_set[1], "eval"))

        self.model = xgb.train(
            params,
            xgb.DMatrix(X, y),
            num_boost_round=n_rounds,
            evals=evals,
            early_stopping_rounds=50,
            verbose_eval=False,
        )
        self.n_trees_ = self.model.num_boosted_rounds()

    def _fit_sklearn(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        from sklearn.ensemble import GradientBoostingRegressor

        params = {**self.params, "random_state": self.random_state}
        self.model = GradientBoostingRegressor(**params)
        self.model.fit(X, y)
        self.n_trees_ = getattr(
            self.model, "n_estimators_", self.params.get("n_estimators", 100)
        )

    # ------------------------------------------------------------------
    # Leaf prediction
    # ------------------------------------------------------------------
    def predict_leaves(self, X: np.ndarray) -> np.ndarray:
        """Return leaf indices for each sample in each tree.

        Each entry (i, t) is the leaf index of sample i in tree t.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        leaf_indices : ndarray of shape (n_samples, n_trees)
        """
        if self.engine == "lightgbm":
            return self.model.predict(X, pred_leaf=True)
        elif self.engine == "xgboost":
            import xgboost as xgb
            return self.model.predict(xgb.DMatrix(X), pred_leaf=True)
        elif self.engine == "sklearn":
            return self.model.apply(X)
        raise RuntimeError("Model not fitted.")

    # ------------------------------------------------------------------
    # Leaf offset computation for one-hot encoding
    # ------------------------------------------------------------------
    def _compute_leaf_offsets(self) -> None:
        """Precompute one-hot column offsets for each tree's leaf indices.

        For tree t with L_t leaves, the one-hot embedding for sample i
        has a 1 at position  offset[t] + leaf_idx[i, t].
        """
        if self.engine == "lightgbm":
            self._leaf_offsets_ = self._compute_lightgbm_offsets()
        elif self.engine == "xgboost":
            self._leaf_offsets_ = self._compute_xgboost_offsets()
        elif self.engine == "sklearn":
            self._leaf_offsets_ = self._compute_sklearn_offsets()

    def _compute_lightgbm_offsets(self) -> np.ndarray:
        """Extract per-tree leaf counts via dump_model (works across LightGBM versions)."""
        model_dump = self.model.dump_model()
        tree_infos = model_dump["tree_info"]
        # update n_trees_ in case dump differs
        self.n_trees_ = len(tree_infos)
        offsets = np.zeros(self.n_trees_, dtype=np.int64)
        pixel = 0
        for t, tree_info in enumerate(tree_infos):
            offsets[t] = pixel
            pixel += tree_info["num_leaves"]
        return offsets

    def _compute_xgboost_offsets(self) -> np.ndarray:
        import json
        config = json.loads(self.model.save_config())
        max_leaves = 2 ** config.get("max_depth", 6)
        offsets = np.arange(0, self.n_trees_ * max_leaves, max_leaves, dtype=np.int64)
        return offsets

    def _compute_sklearn_offsets(self) -> np.ndarray:
        offsets = np.zeros(self.n_trees_, dtype=np.int64)
        pixel = 0
        for t in range(self.n_trees_):
            offsets[t] = pixel
            tree = self.model.estimators_[t][0] if hasattr(
                self.model.estimators_[t], "__len__"
            ) else self.model.estimators_[t]
            pixel += tree.tree_.n_node_leaves
        return offsets

    # ------------------------------------------------------------------
    # One-hot encoding
    # ------------------------------------------------------------------
    def leaves_to_onehot(self, leaf_indices: np.ndarray) -> np.ndarray:
        """Convert leaf indices to dense one-hot embedding matrix.

        Parameters
        ----------
        leaf_indices : ndarray of shape (n_samples, n_trees)
            Leaf indices from ``predict_leaves``.

        Returns
        -------
        onehot : ndarray of shape (n_samples, total_leaves)
            Sparse binary feature vectors with exactly n_trees non-zero entries
            per row.
        """
        n_samples, n_trees = leaf_indices.shape
        if self._leaf_offsets_ is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        total_leaves = int(self._leaf_offsets_[-1] + self._estimate_leaves_per_tree())
        onehot = np.zeros((n_samples, total_leaves), dtype=np.float32)

        for t in range(n_trees):
            offset = self._leaf_offsets_[t]
            indices = leaf_indices[:, t].astype(np.int64)
            # Vectorized column assignment: (n_samples,) -> (n_samples,) columns
            cols = offset + indices
            # Guard against out-of-range
            valid = cols < total_leaves
            onehot[np.arange(n_samples)[valid], cols[valid]] = 1.0

        return onehot

    def _estimate_leaves_per_tree(self) -> int:
        """Estimate max leaves in any tree for one-hot sizing."""
        if self.engine == "lightgbm":
            model_dump = self.model.dump_model()
            return max(tree["num_leaves"] for tree in model_dump["tree_info"])
        return 2 ** self.params.get("max_depth", 6)

    def leaves_to_sparse_onehot(self, leaf_indices: np.ndarray) -> csr_matrix:
        """Convert leaf indices to sparse one-hot CSR matrix.

        Memory-efficient alternative to ``leaves_to_onehot`` for large N.

        Parameters
        ----------
        leaf_indices : ndarray of shape (n_samples, n_trees)

        Returns
        -------
        onehot_csr : csr_matrix of shape (n_samples, total_leaves)
        """
        n_samples, n_trees = leaf_indices.shape
        if self._leaf_offsets_ is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")

        total_leaves = int(self._leaf_offsets_[-1] + self._estimate_leaves_per_tree())

        # Build COO format: data is (sample, tree) = (i, t)
        # leaf_indices.ravel() in C order: [s0_t0, s0_t1, ..., s0_tT, s1_t0, ...]
        # rows[i*T + t] = i, cols[i*T + t] = leaf_indices[i,t] + offset[t]
        rows = np.repeat(np.arange(n_samples), n_trees)
        cols = leaf_indices.ravel().astype(np.int64)
        for t in range(n_trees):
            cols[t::n_trees] += self._leaf_offsets_[t]

        data = np.ones(n_samples * n_trees, dtype=np.float32)
        return csr_matrix(
            (data, (rows, cols)),
            shape=(n_samples, total_leaves),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Tree kernel
    # ------------------------------------------------------------------
    def compute_tree_kernel(
        self,
        leaf_idx_a: np.ndarray,
        leaf_idx_b: np.ndarray,
    ) -> np.ndarray:
        """Compute the tree kernel between two sets of leaf indices.

        K(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]

        Parameters
        ----------
        leaf_idx_a : ndarray of shape (n_a, n_trees)
        leaf_idx_b : ndarray of shape (n_b, n_trees)

        Returns
        -------
        kernel : ndarray of shape (n_a, n_b)
            Kernel values in [0, 1] — the fraction of shared leaf assignments.
        """
        n_a, n_trees = leaf_idx_a.shape
        n_b = leaf_idx_b.shape[0]
        kernel = np.zeros((n_a, n_b), dtype=np.float64)

        for t in range(n_trees):
            # Broadcasting: (n_a, 1) == (n_b,) -> (n_a, n_b)
            kernel += (leaf_idx_a[:, [t]] == leaf_idx_b[:, t]).astype(np.float64)

        return kernel / float(n_trees)

    # ------------------------------------------------------------------
    # Prediction (GBDT baseline)
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Raw GBDT predictions (baseline)."""
        if self.engine == "lightgbm":
            return self.model.predict(X)
        elif self.engine == "xgboost":
            import xgboost as xgb
            return self.model.predict(xgb.DMatrix(X))
        elif self.engine == "sklearn":
            return self.model.predict(X)
        raise RuntimeError("Model not fitted.")

    # ------------------------------------------------------------------
    # sklearn compatibility
    # ------------------------------------------------------------------
    def _validate_data(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        X = np.asarray(X, dtype=np.float64)
        if y is not None:
            y = np.asarray(y, dtype=np.float64).ravel()
        return X, y

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Return GBDT feature importances."""
        if self.engine == "lightgbm":
            return self.model.feature_importance(importance_type=importance_type)
        elif self.engine == "xgboost":
            scores = self.model.get_score(importance_type=importance_type)
            imp = np.zeros(self.n_features_in_)
            for fid, val in scores.items():
                idx = int(fid.replace("f", ""))
                if idx < self.n_features_in_:
                    imp[idx] = val
            return imp
        elif self.engine == "sklearn":
            return self.model.feature_importances_
        raise RuntimeError("Model not fitted.")
