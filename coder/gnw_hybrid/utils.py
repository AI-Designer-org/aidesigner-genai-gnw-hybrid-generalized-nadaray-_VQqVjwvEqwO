"""Utility functions for metrics, data generation, and result tracking."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split


# ======================================================================
# Parameter Count Helper
# ======================================================================

def count_params(model: nn.Module) -> None:
    """Print total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,} | Trainable: {trainable:,}")


# ======================================================================
# Evaluation Metrics
# ======================================================================

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute standard regression metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Ground truth.
    y_pred : ndarray of shape (n_samples,)
        Predictions.

    Returns
    -------
    dict with keys 'rmse', 'mae', 'r2'
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute standard classification metrics.

    Parameters
    ----------
    y_true : ndarray of shape (n_samples,)
        Ground truth labels.
    y_pred : ndarray of shape (n_samples,)
        Predicted labels.
    y_proba : ndarray of shape (n_samples, n_classes), optional
        Predicted probabilities for AUC-ROC.

    Returns
    -------
    dict with keys 'accuracy', 'f1', and optionally 'auc_roc'
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        metrics["auc_roc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
    return metrics


# ======================================================================
# Dataset Helpers
# ======================================================================

def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train/val/test sets.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    val_size : float, default=0.15
    test_size : float, default=0.15
    random_state : int, default=42

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ======================================================================
# Synthetic Data Generators
# ======================================================================

def make_smooth_regression(
    n_samples: int = 1000,
    n_features: int = 20,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate smooth linear regression data.

    y = X @ w + noise with a few large coefficients.
    Tests KRR value head (good at smooth functions).

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    w = np.zeros(n_features)
    w[:5] = rng.randn(5) * 2.0
    y = X @ w + noise * rng.randn(n_samples)
    return X, y


def make_step_regression(
    n_samples: int = 1000,
    n_features: int = 20,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate step-function regression data.

    y = I(x1 > 0) + I(x2 > 0.5) + noise.
    Tests GBDT (good at piecewise constant functions).

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    y = (X[:, 0] > 0).astype(float) + (X[:, 1] > 0.5).astype(float)
    y += noise * rng.randn(n_samples)
    return X, y


def make_interaction_regression(
    n_samples: int = 1000,
    n_features: int = 20,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate regression with multiplicative interactions.

    y = x1 * x2 + sin(x3) + exp(-x4^2) + noise.
    Tests ability to capture multiplicative interactions.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features) * 2.0
    y = (
        X[:, 0] * X[:, 1]
        + np.sin(X[:, 2])
        + np.exp(-(X[:, 3] ** 2))
    )
    y += noise * rng.randn(n_samples)
    y = y / np.std(y)
    return X, y


def make_mixed_regression(
    n_samples: int = 1000,
    n_features: int = 20,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate regression with both smooth and step components.

    y = sin(x1) + I(x2 > 0) + x3^2 + noise.
    Tests ability to handle mixed function types.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features)
    y = (
        np.sin(X[:, 0])
        + (X[:, 1] > 0).astype(float)
        + X[:, 3] ** 2
    )
    y += noise * rng.randn(n_samples)
    y = y / np.std(y)
    return X, y


# ======================================================================
# Result Tracking
# ======================================================================

class ResultsTracker:
    """Track experiment results across models and datasets."""

    def __init__(self) -> None:
        self.results: List[Dict] = []

    def add(
        self,
        model_name: str,
        dataset: str,
        metrics: Dict[str, float],
        params: Optional[Dict] = None,
    ) -> None:
        """Record a result entry.

        Parameters
        ----------
        model_name : str
            Name/identifier of the model.
        dataset : str
            Name of the dataset.
        metrics : dict
            Evaluation metrics (rmse, mae, r2, accuracy, etc.).
        params : dict, optional
            Hyperparameters for reproducibility.
        """
        entry: Dict = {"model": model_name, "dataset": dataset, **metrics}
        if params:
            entry["params"] = params
        self.results.append(entry)

    def to_dataframe(self):
        """Convert results to pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame(self.results)

    def summary(self) -> str:
        """Print a formatted summary table."""
        if not self.results:
            return "No results recorded."
        df = self.to_dataframe()
        summary_cols = [
            c for c in df.columns if c not in ("model", "dataset", "params")
        ]
        return df.groupby(["dataset", "model"])[summary_cols].mean().to_string()

    def save(self, path: str) -> None:
        """Save results to CSV."""
        self.to_dataframe().to_csv(path, index=False)
