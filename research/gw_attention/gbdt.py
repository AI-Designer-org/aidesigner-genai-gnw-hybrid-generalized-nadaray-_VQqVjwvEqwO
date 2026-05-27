"""GBDT wrapper with leaf-membership extraction for Q/K computation.

Trains a LightGBM (or optionally XGBoost) gradient-boosted decision tree
ensemble, then extracts per-sample per-tree leaf indices to build the
sparse one-hot embedding space used as queries (Q) and keys (K) in the
GNW attention mechanism.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional, Tuple, Union

from sklearn.base import BaseEstimator, RegressorMixin


class LeafExtractor(BaseEstimator, RegressorMixin):
    """Train a GBDT and extract leaf-membership vectors.

    After fitting, each sample is mapped to a leaf index in each tree.
    The collection of leaf indices across all trees forms a sparse
    binary feature vector (one-hot within each tree) that serves as
    the Q/K embedding in the GNW attention mechanism.

    Parameters
    ----------
    engine : str
        Which GBDT engine to use. One of {'lightgbm', 'xgboost', 'sklearn'}.
        Default: 'lightgbm'.
    params : dict, optional
        Hyperparameters passed to the GBDT engine. If None, sensible
        defaults are used for the chosen engine.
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
        self.model: Any = None
        self.n_trees_: int = 0
        self.n_features_in_: int = 0
        self._leaf_offsets_: Optional[np.ndarray] = None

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
            raise ValueError(f"Unknown engine: {engine}. Use 'lightgbm', 'xgboost', or 'sklearn'.")

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "LeafExtractor":
        """Train the GBDT ensemble.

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
        X, y = self._validate_data(X, y)

        if self.engine == "lightgbm":
            self._fit_lightgbm(X, y, eval_set)
        elif self.engine == "xgboost":
            self._fit_xgboost(X, y, eval_set)
        elif self.engine == "sklearn":
            self._fit_sklearn(X, y, eval_set)
        else:
            raise ValueError(f"Unknown engine: {self.engine}")

        # Precompute one-hot offsets for leaf indices
        self._compute_leaf_offsets()
        return self

    def _fit_lightgbm(
        self, X: np.ndarray, y: np.ndarray,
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
            params.pop("n_estimators")  # passed as num_boost_round
        n_rounds = self.params.get("n_estimators", 100)

        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=n_rounds,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=[lgb.early_stopping(50)],
        )
        self.n_trees_ = self.model.num_trees()

    def _fit_xgboost(
        self, X: np.ndarray, y: np.ndarray,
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
        self, X: np.ndarray, y: np.ndarray,
        eval_set: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        from sklearn.ensemble import GradientBoostingRegressor

        params = {**self.params, "random_state": self.random_state}
        self.model = GradientBoostingRegressor(**params)
        self.model.fit(X, y)
        # Use n_estimators_ (actual after early stopping) or n_estimators
        self.n_trees_ = getattr(self.model, "n_estimators_", self.params.get("n_estimators", 100))

    # ------------------------------------------------------------------
    # Leaf prediction
    # ------------------------------------------------------------------
    def predict_leaves(self, X: np.ndarray) -> np.ndarray:
        """Return leaf indices for each sample in each tree.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input data.

        Returns
        -------
        leaf_indices : ndarray of shape (n_samples, n_trees)
            For each sample and tree, the leaf index assigned by routing.
        """
        if self.engine == "lightgbm":
            return self.model.predict(X, pred_leaf=True)
        elif self.engine == "xgboost":
            return self.model.predict(xgb.DMatrix(X), pred_leaf=True)
        elif self.engine == "sklearn":
            # sklearn GB doesn't have pred_leaf; use decision_path
            return self._sklearn_predict_leaves(X)
        raise RuntimeError("Model not fitted.")

    def _sklearn_predict_leaves(self, X: np.ndarray) -> np.ndarray:
        """Extract leaf indices from sklearn GBRT via apply()."""
        leaves = self.model.apply(X)  # shape (n_samples, n_estimators)
        return leaves

    # ------------------------------------------------------------------
    # Leaf embedding (one-hot)
    # ------------------------------------------------------------------
    def _compute_leaf_offsets(self) -> None:
        """Precompute one-hot offsets for each tree's leaf indices.

        For each tree t with L_t leaves, the one-hot embedding for
        sample i has a 1 at position offset[t] + leaf_idx[i, t].
        """
        if self.engine == "lightgbm":
            self._leaf_offsets_ = self._compute_lightgbm_offsets()
        elif self.engine == "xgboost":
            self._leaf_offsets_ = self._compute_xgboost_offsets()
        elif self.engine == "sklearn":
            self._leaf_offsets_ = self._compute_sklearn_offsets()

    def _compute_lightgbm_offsets(self) -> np.ndarray:
        offsets = np.zeros(self.n_trees_, dtype=np.int64)
        pixel = 0
        for t in range(self.n_trees_):
            offsets[t] = pixel
            # LightGBM uses 0-based leaf indices; num_leaves per tree
            num_leaves = self.model.num_leaves(t)
            pixel += num_leaves
        return offsets

    def _compute_xgboost_offsets(self) -> np.ndarray:
        # XGBoost leaf indices count up; get num_leaves per tree
        n_trees = self.n_trees_
        # Sample training data to find max leaf per tree
        # We need dummy data to probe; use a better approach via model dump
        import json
        config = json.loads(self.model.save_config())
        max_leaves = config.get("max_depth", 6)
        max_leaves = 2 ** max_leaves  # upper bound
        offsets = np.arange(0, n_trees * max_leaves, max_leaves, dtype=np.int64)
        return offsets

    def _compute_sklearn_offsets(self) -> np.ndarray:
        offsets = np.zeros(self.n_trees_, dtype=np.int64)
        pixel = 0
        for t in range(self.n_trees_):
            offsets[t] = pixel
            tree = self.model.estimators_[t][0] if hasattr(self.model.estimators_[t], '__len__') else self.model.estimators_[t]
            pixel += tree.tree_.n_node_leaves
        return offsets

    def leaves_to_onehot(self, leaf_indices: np.ndarray) -> np.ndarray:
        """Convert leaf indices to dense one-hot embedding vectors.

        Parameters
        ----------
        leaf_indices : ndarray of shape (n_samples, n_trees)
            Leaf indices from `predict_leaves`.

        Returns
        -------
        onehot : ndarray of shape (n_samples, total_leaves)
            Sparse binary feature vectors. total_leaves = sum(num_leaves_t).
        """
        n_samples = leaf_indices.shape[0]
        total_dim = int(self._leaf_offsets_[-1] + self._estimate_leaves_per_tree())
        onehot = np.zeros((n_samples, total_dim), dtype=np.float32)
        for t in range(self.n_trees_):
            offset = self._leaf_offsets_[t]
            indices = leaf_indices[:, t].astype(np.int64)
            # Guard against out-of-range
            max_idx = offset + int(self._estimate_leaves_per_tree())
            for i in range(n_samples):
                pos = offset + indices[i]
                if pos < total_dim:
                    onehot[i, pos] = 1.0
        return onehot

    def _estimate_leaves_per_tree(self) -> int:
        """Estimate max number of leaves in any tree for one-hot sizing."""
        if self.engine == "lightgbm":
            return max(self.model.num_leaves(t) for t in range(self.n_trees_))
        elif self.engine == "xgboost":
            return 2 ** self.params.get("max_depth", 6)
        else:
            return 2 ** self.params.get("max_depth", 6)

    # ------------------------------------------------------------------
    # Prediction (GBDT baseline)
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Raw GBDT predictions (baseline / Phase 1 reference)."""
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
    def _validate_data(self, X, y=None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        X = np.asarray(X, dtype=np.float64)
        if y is not None:
            y = np.asarray(y, dtype=np.float64).ravel()
        return X, y

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Return feature importances from the trained model."""
        if self.engine == "lightgbm":
            return self.model.feature_importance(importance_type=importance_type)
        elif self.engine == "xgboost":
            import xgboost as xgb
            scores = self.model.get_score(importance_type=importance_type)
            # Map to full feature array
            imp = np.zeros(self.n_features_in_)
            for fid, val in scores.items():
                idx = int(fid.replace("f", ""))
                if idx < self.n_features_in_:
                    imp[idx] = val
            return imp
        elif self.engine == "sklearn":
            return self.model.feature_importances_
        raise RuntimeError("Model not fitted.")
