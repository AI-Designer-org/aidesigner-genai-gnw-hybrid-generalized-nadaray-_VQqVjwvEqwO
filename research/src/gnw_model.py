"""
GNWModel — Generalized Nadaraya-Watson hybrid model.

End-to-end pipeline:

  1. **Geometry** (GBDT) learns the task-adaptive partition → leaf
     embeddings as queries (Q) and keys (K).
  2. **Value head** (KRR or MLP) is trained on the frozen leaf features
     to produce custom value representations (V).
  3. **Attention aggregation** computes :math:`\\hat{y}(x) =
     \\frac{\\sum_i K(x, x_i) \\, v_i}{\\sum_i K(x, x_i)}` — a
     zero-temperature Q·K·V attention where non-linearity is entirely
     front-loaded in the tree routing.
"""

import numpy as np
from typing import Optional, Union, Callable

from .tree_geometry import TreeGeometry
from .value_heads import (
    BaseValueHead,
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
)


class GNWModel:
    """Generalized Nadaraya-Watson hybrid model.

    Parameters
    ----------
    n_estimators : int, default=200
        Number of trees in the GBDT ensemble.
    max_depth : int, default=6
        Maximum tree depth.
    learning_rate : float, default=0.1
        GBDT learning rate.
    value_method : str, default='krr'
        One of ``'krr'``, ``'mlp'``, or ``'identity'``.
    value_alpha : float, default=0.1
        KRR regularization strength (when ``value_method='krr'``).
    mlp_kw : dict, optional
        Keyword arguments for :class:`MLPValueHead`.
    use_attention : bool, default=True
        If ``True``, the final prediction uses attention aggregation
        over training values. If ``False``, only the value head is used.
    random_state : int, default=42
    verbosity : int, default=0
    tree_kw : dict, optional
        Additional keyword arguments for :class:`TreeGeometry`.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        value_method: str = "krr",          # "krr", "mlp", "identity"
        value_alpha: float = 0.1,
        mlp_kw: Optional[dict] = None,
        use_attention: bool = True,
        kernel_temperature: Optional[float] = None,
        random_state: int = 42,
        verbosity: int = 0,
        **tree_kw,
    ):
        """Parameters
        ----------
        kernel_temperature : float or None, default=None
            Temperature for tree-kernel sharpening.

            - ``None`` (default): raw tree kernel
              ``w_i = K(x, x_i)`` (zero-temperature NW estimator as
              described in the paper).
            - ``float > 0``: exponential transform
              ``w_i = exp(K(x, x_i) / temperature)``.

            The raw kernel can be diffuse when many training samples
            share a few leaves by chance; a temperature < 5.0 sharpens
            the attention to focus on the most similar samples.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.value_method = value_method
        self.value_alpha = value_alpha
        self.mlp_kw = mlp_kw or {}
        self.use_attention = use_attention
        self.kernel_temperature = kernel_temperature
        self.random_state = random_state
        self.verbosity = verbosity
        self.tree_kw = tree_kw

        # --- built by fit() ---
        self.geometry_: Optional[TreeGeometry] = None
        self.value_head_: Optional[BaseValueHead] = None
        self.train_leaf_indices_: Optional[np.ndarray] = None
        self.train_values_: Optional[np.ndarray] = None
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GNWModel":
        """Fit the full GNW pipeline.

        Steps
        -----
        1. Train GBDT → learn partition geometry.
        2. Extract global leaf indices (sparse Q/K).
        3. Fit value head (V) on leaf features.
        4. Compute training values for the attention bank.
        """
        X = np.asarray(X)
        y = np.asarray(y).ravel()
        self.X_train_ = X
        self.y_train_ = y

        # ----- Step 1: Geometry -----
        self.geometry_ = TreeGeometry(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            verbosity=self.verbosity,
            **self.tree_kw,
        )
        self.geometry_.fit(X, y)

        # ----- Step 2: Extract leaf embeddings -----
        leaf_indices = self.geometry_.get_global_leaf_indices(X)
        self.train_leaf_indices_ = leaf_indices
        phi_train = self.geometry_.get_leaf_embedding(X, sparse=True)

        # ----- Step 3: Build and fit value head -----
        self.value_head_ = self._build_value_head()
        if isinstance(self.value_head_, MLPValueHead):
            self.value_head_.fit(phi_train, y, leaf_indices=leaf_indices)
        else:
            self.value_head_.fit(phi_train, y)

        # ----- Step 4: Compute training values for attention -----
        if isinstance(self.value_head_, MLPValueHead):
            self.train_values_ = self.value_head_.predict(leaf_indices)
        elif isinstance(self.value_head_, IdentityValueHead):
            self.train_values_ = self.value_head_.train_values_
        else:
            self.train_values_ = self.value_head_.predict(phi_train)

        return self

    def _build_value_head(self) -> BaseValueHead:
        if self.value_method == "krr":
            return KRRValueHead(alpha=self.value_alpha, use_tree_kernel=True)
        elif self.value_method == "mlp":
            return MLPValueHead(
                total_leaves=self.geometry_.total_leaves_,
                n_trees=self.geometry_.n_trees_,
                **self.mlp_kw,
            )
        elif self.value_method == "identity":
            return IdentityValueHead()
        else:
            raise ValueError(
                f"Unknown value_method='{self.value_method}'. "
                "Choose 'krr', 'mlp', or 'identity'."
            )

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the GNW operator.

        If ``use_attention=True``: use attention aggregation over the
        training-set values (GNW).
        If ``use_attention=False``: use only the value head directly.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
        """
        if self.geometry_ is None:
            raise RuntimeError("GNWModel not fitted.")
        if self.use_attention:
            return self._predict_attention(X)
        else:
            return self._predict_direct(X)

    def _predict_direct(self, X: np.ndarray) -> np.ndarray:
        """Predict using only the value head (no attention)."""
        leaf_idx = self.geometry_.get_global_leaf_indices(X)
        if isinstance(self.value_head_, MLPValueHead):
            return self.value_head_.predict(leaf_idx)
        else:
            phi = self.geometry_.get_leaf_embedding(X, sparse=True)
            return self.value_head_.predict(phi)

    def _predict_attention(self, X: np.ndarray) -> np.ndarray:
        """Predict using GNW attention aggregation.

        The raw tree kernel :math:`K(x, x_i)` counts shared leaves.
        Because many training samples share a few leaves by chance,
        the raw kernel can be diffuse (most weight spread across many
        weakly-similar points). The optional ``kernel_temperature``
        sharpens the kernel exponentially:

        .. math::

            w_i = \\exp\\big(K(x, x_i) / \\tau\\big)

        where :math:`\\tau` = ``kernel_temperature``.
        When :math:`\\tau = \\text{None}`, :math:`w_i = K(x, x_i)`
        (the raw zero-temperature NW estimator).
        """
        # Tree kernel between test and every training sample
        K = self.geometry_.compute_tree_kernel(X, self.X_train_)   # (m, n_train)

        # Optional temperature sharpening
        if self.kernel_temperature is not None and self.kernel_temperature > 0:
            K = np.exp(K / self.kernel_temperature)

        # Normalize — avoid division by zero
        K_sum = K.sum(axis=1, keepdims=True)
        K_sum = np.where(K_sum < 1e-12, 1.0, K_sum)
        W = K / K_sum                                                # (m, n_train)

        # Weighted sum of training values
        return (W @ self.train_values_).ravel()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    def n_params_value_head(self) -> int:
        """Estimated number of trainable parameters in the value head."""
        if isinstance(self.value_head_, KRRValueHead):
            return 0  # non-parametric
        if isinstance(self.value_head_, MLPValueHead) and self.value_head_.model_ is not None:
            return sum(p.numel() for p in self.value_head_.model_.parameters())
        return 0

    def __repr__(self) -> str:
        if self.geometry_ is None:
            return "GNWModel(unfitted)"
        return (
            f"GNWModel(trees={self.geometry_.n_trees_}, "
            f"leaves={self.geometry_.total_leaves_}, "
            f"value={self.value_method}, "
            f"attention={self.use_attention})"
        )
