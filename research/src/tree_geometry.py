"""
TreeGeometry — GBDT ensemble for learning task-adaptive input geometry.

Trains an XGBoost ensemble and extracts hard-routed, one-hot leaf-membership
embeddings that serve as queries (Q) and keys (K) for the GNW attention
mechanism.
"""

import numpy as np
from scipy.sparse import csr_matrix
import xgboost as xgb
from typing import Optional, Tuple, Union


class TreeGeometry:
    """Learns input-space geometry via a GBDT ensemble.

    After fitting, ``apply(X)`` returns per-tree leaf indices and
    ``get_leaf_embedding(X)`` returns sparse one-hot embeddings whose
    dot product equals the *tree kernel* — the number of shared leaves
    between any two samples.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        min_child_weight: int = 1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        reg_alpha: float = 0.0,
        random_state: int = 42,
        verbosity: int = 0,
        **kwargs,
    ):
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_child_weight=min_child_weight,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            random_state=random_state,
            verbosity=verbosity,
        )
        self.params.update(kwargs)

        # --- filled by fit() ---
        self.model_: Optional[Union[xgb.XGBRegressor, xgb.XGBClassifier]] = None
        self.n_features_in_: Optional[int] = None
        self.n_trees_: Optional[int] = None
        self.n_leaves_per_tree_: Optional[np.ndarray] = None
        self.total_leaves_: Optional[int] = None
        self.leaf_offsets_: Optional[np.ndarray] = None
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "TreeGeometry":
        """Train the GBDT ensemble.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        n_unique = len(np.unique(y))
        if n_unique == 2:
            self.model_ = xgb.XGBClassifier(**self.params)
        else:
            self.model_ = xgb.XGBRegressor(**self.params)

        self.model_.fit(X, y)
        self.X_train_ = np.asarray(X)
        self.y_train_ = np.asarray(y).ravel()
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else X.shape[1]

        # Count leaves per tree from the fitted model
        leaf_idx = self._get_leaf_indices(X)
        self.n_trees_ = leaf_idx.shape[1]
        self.n_leaves_per_tree_ = np.array(
            [int(leaf_idx[:, t].max()) + 1 for t in range(self.n_trees_)]
        )
        self.total_leaves_ = int(np.sum(self.n_leaves_per_tree_))

        # Build offset array for global leaf indexing
        self.leaf_offsets_ = np.zeros(self.n_trees_ + 1, dtype=np.int64)
        for t in range(self.n_trees_):
            self.leaf_offsets_[t + 1] = self.leaf_offsets_[t] + self.n_leaves_per_tree_[t]

        return self

    # ------------------------------------------------------------------
    # Leaf index extraction
    # ------------------------------------------------------------------
    def apply(self, X: np.ndarray) -> np.ndarray:
        """Get per-tree leaf indices.

        Returns shape ``(n_samples, n_trees)`` with 0-based leaf indices
        for each tree independently.
        """
        return self._get_leaf_indices(X)

    def get_global_leaf_indices(self, X: np.ndarray) -> np.ndarray:
        """Get globally-offset leaf indices.

        Each tree's leaf indices are shifted so they form a contiguous
        range ``[0, total_leaves_)`` across all trees.
        """
        leaf_idx = self._get_leaf_indices(X)
        global_idx = np.zeros_like(leaf_idx)
        for t in range(self.n_trees_):
            global_idx[:, t] = leaf_idx[:, t] + self.leaf_offsets_[t]
        return global_idx

    def _get_leaf_indices(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("TreeGeometry not fitted. Call fit() first.")
        result = self.model_.apply(X)
        # xgboost may return a DataFrame or 2D array
        return np.asarray(result, dtype=np.int64)

    # ------------------------------------------------------------------
    # Leaf embedding  (sparse one-hot)
    # ------------------------------------------------------------------
    def get_leaf_embedding(self, X: np.ndarray, sparse: bool = True):
        """Build the one-hot leaf-membership embedding φ(X).

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
        sparse : bool, default=True
            Return a ``scipy.sparse.csr_matrix`` when True.

        Returns
        -------
        embedding : csr_matrix or ndarray, shape (n_samples, total_leaves_)
            One-hot per tree — exactly ``n_trees_`` non-zero entries per row.
        """
        global_idx = self.get_global_leaf_indices(X)
        n, T = global_idx.shape

        if sparse:
            row = np.repeat(np.arange(n), T)
            col = global_idx.ravel()
            data = np.ones(n * T, dtype=np.float64)
            return csr_matrix((data, (row, col)), shape=(n, self.total_leaves_))
        else:
            emb = np.zeros((n, self.total_leaves_), dtype=np.float64)
            for t in range(T):
                emb[np.arange(n), global_idx[:, t]] = 1.0
            return emb

    # ------------------------------------------------------------------
    # Tree kernel
    # ------------------------------------------------------------------
    def compute_tree_kernel(
        self, X1: np.ndarray, X2: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute the tree kernel matrix.

        .. math::

            K[i,j] = \\sum_{t=1}^T \\mathbb{1}[\\ell_t(x_i) = \\ell_t(x_j)]

        where :math:`\\ell_t(x)` is the leaf index in tree *t* for sample *x*.

        Parameters
        ----------
        X1 : ndarray of shape (n1, n_features)
        X2 : ndarray of shape (n2, n_features), optional
            When ``None`` the self-kernel ``K(X1, X1)`` is returned.

        Returns
        -------
        K : ndarray of shape (n1, n2)
        """
        if X2 is None:
            X2 = X1
        leaf1 = self._get_leaf_indices(X1)
        leaf2 = self._get_leaf_indices(X2)
        # Broadcast comparison: (n1, 1, T) == (1, n2, T) → (n1, n2, T) → sum over T
        K = np.sum(leaf1[:, np.newaxis, :] == leaf2[np.newaxis, :, :], axis=2)
        return K.astype(np.float64)

    def tree_kernel_from_embeddings(self, Phi1, Phi2=None):
        """Equivalent to compute_tree_kernel but operates on
        pre-computed leaf embeddings.

        ``K = Phi1 @ Phi2.T`` because the tree kernel is a linear kernel
        in leaf-embedding space.
        """
        if Phi2 is None:
            return (Phi1 @ Phi1.T).toarray() if hasattr(Phi1, "toarray") else Phi1 @ Phi1.T
        return (Phi1 @ Phi2.T).toarray() if hasattr(Phi1, "toarray") else Phi1 @ Phi2.T

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def is_classifier(self) -> bool:
        return isinstance(self.model_, xgb.XGBClassifier)

    def n_leaves(self) -> int:
        return self.total_leaves_

    def __repr__(self) -> str:
        if self.model_ is None:
            return "TreeGeometry(unfitted)"
        return (
            f"TreeGeometry(trees={self.n_trees_}, "
            f"leaves={self.total_leaves_}, "
            f"depth={self.params['max_depth']})"
        )
