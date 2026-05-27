"""Baseline models for GNW-Hybrid comparison.

Provides standard baselines required by the research contract:
  1. Raw GBDT — same hyperparams, no refit
  2. KRR on raw input features — no tree embedding
  3. MLP on raw input features — no tree embedding
  4. KRR on leaf embeddings — no attention aggregation
  5. MLP on leaf embeddings — no attention aggregation

Each baseline returns a callable ``predict(X_test) → ndarray`` for
consistent evaluation.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


def train_gbdt_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Train a raw LightGBM GBDT model (no refit, no attention).

    Parameters
    ----------
    X_train : ndarray of shape (n_train, n_features)
    y_train : ndarray of shape (n_train,)
    params : dict, optional
        GBDT hyperparameters.
    X_val, y_val : ndarray, optional
        Validation set for early stopping.

    Returns
    -------
    predict_fn : (X_test) -> ndarray
    """
    from .geometry import TreeKernelGeometry

    if params is None:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "verbosity": -1,
        }

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params=params,
        random_state=42,
    )
    eval_set = (
        (X_val, y_val)
        if X_val is not None and y_val is not None
        else None
    )
    geo.fit(X_train, y_train, eval_set=eval_set)

    def predict_fn(X_test: np.ndarray) -> np.ndarray:
        return geo.predict(X_test)

    return predict_fn


def train_krr_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
    kernel: str = "rbf",
    gamma: Optional[float] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Train KRR on raw input features (no tree embedding).

    Parameters
    ----------
    X_train : ndarray of shape (n_train, n_features)
    y_train : ndarray of shape (n_train,)
    alpha : float, default=1.0
        Ridge regularization.
    kernel : str, default='rbf'
        Kernel type.
    gamma : float, optional
        Kernel bandwidth.

    Returns
    -------
    predict_fn : (X_test) -> ndarray
    """
    from sklearn.kernel_ridge import KernelRidge

    kernel_params: Dict[str, Any] = {"kernel": kernel}
    if kernel == "rbf":
        kernel_params["gamma"] = gamma if gamma is not None else 1.0 / X_train.shape[1]

    model = KernelRidge(alpha=alpha, **kernel_params)
    model.fit(X_train, y_train)

    def predict_fn(X_test: np.ndarray) -> np.ndarray:
        return model.predict(X_test).ravel()

    return predict_fn


def train_mlp_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dims: Optional[List[int]] = None,
    activation: str = "relu",
    learning_rate: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    device: str = "cpu",
    verbose: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Train an MLP on raw input features (no tree embedding).

    Parameters
    ----------
    X_train : ndarray of shape (n_train, n_features)
    y_train : ndarray of shape (n_train,)
    hidden_dims : list of int, default=[64, 32]
    activation : str, default='relu'
    learning_rate : float, default=1e-3
    epochs : int, default=200
    batch_size : int, default=64
    weight_decay : float, default=1e-4
    dropout : float, default=0.1
    device : str, default='cpu'
    verbose : bool, default=False

    Returns
    -------
    predict_fn : (X_test) -> ndarray
    """
    from .value_heads import MLPValueHead

    model = MLPValueHead(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims or [64, 32],
        activation=activation,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        weight_decay=weight_decay,
        dropout=dropout,
        device=device,
        verbose=verbose,
    )
    model.fit(X_train, y_train)

    def predict_fn(X_test: np.ndarray) -> np.ndarray:
        return model.predict(X_test)

    return predict_fn


def train_direct_v_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    geometry_params: Optional[Dict[str, Any]] = None,
    value_head_type: str = "krr",
    value_head_params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
) -> Callable[[np.ndarray], np.ndarray]:
    """Train a V-only model (no attention aggregation).

    Trains GBDT geometry + value head, but predicts using only the
    value head (no attention weighting over training samples).

    This is the key ablation: does attention aggregation improve over
    direct V(φ(x)) prediction?

    Parameters
    ----------
    X_train : ndarray of shape (n_train, n_features)
    y_train : ndarray of shape (n_train,)
    geometry_params : dict, optional
        GBDT parameters for geometry extraction.
    value_head_type : str, default='krr'
        'krr', 'mlp', 'linear', or 'identity'.
    value_head_params : dict, optional
        Parameters for the value head.
    random_state : int, default=42

    Returns
    -------
    predict_fn : (X_test) -> ndarray
    """
    from .geometry import TreeKernelGeometry
    from .value_heads import (
        KRRValueHead,
        MLPValueHead,
        LinearValueHead,
        IdentityValueHead,
    )

    if geometry_params is None:
        geometry_params = {
            "n_estimators": 100,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbosity": -1,
        }

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params=geometry_params,
        random_state=random_state,
    )
    geo.fit(X_train, y_train)

    train_leaves = geo.train_leaves_
    value_features = geo.leaves_to_onehot(train_leaves)

    vhp = value_head_params or {}
    if value_head_type == "krr":
        from sklearn.kernel_ridge import KernelRidge
        head = KernelRidge(
            alpha=vhp.get("alpha", 1.0),
            kernel="precomputed",
        )
        K_train = geo.compute_tree_kernel(train_leaves, train_leaves)
        head.fit(K_train, y_train)
    elif value_head_type == "mlp":
        head = MLPValueHead(
            input_dim=value_features.shape[1],
            hidden_dims=vhp.get("hidden_dims", [64, 32]),
            epochs=vhp.get("epochs", 100),
            batch_size=vhp.get("batch_size", 256),
            verbose=False,
        )
        head.fit(value_features, y_train)
    elif value_head_type == "linear":
        head = LinearValueHead(alpha=vhp.get("alpha", 1.0))
        head.fit(value_features, y_train)
    elif value_head_type == "identity":
        head = IdentityValueHead()
        head.fit(value_features, y_train)
    else:
        raise ValueError(f"Unknown value_head_type: {value_head_type}")

    def predict_fn(X_test: np.ndarray) -> np.ndarray:
        test_leaves = geo.predict_leaves(X_test)

        if value_head_type == "krr":
            K_test = geo.compute_tree_kernel(test_leaves, train_leaves)
            return head.predict(K_test).ravel()
        else:
            test_features = geo.leaves_to_onehot(test_leaves)
            return head.predict(test_features).ravel()

    return predict_fn
