"""Utility functions for experiments, evaluation, and diagnostics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from typing import Any, Callable, Dict, List, Optional, Tuple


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
    metrics : dict
        {'rmse': ..., 'mae': ..., 'r2': ...}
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
    metrics : dict
        {'accuracy': ..., 'f1': ..., 'auc_roc': ... (if y_proba provided)}
    """
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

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
    """Generate smooth regression data.

    y = X @ w + noise where w has a few large coefficients.
    Suitable for testing KRR value head (good at smooth functions).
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

    y = I(x1 > 0) + I(x2 > 0.5) + noise
    Suitable for testing GBDT (good at piecewise constant functions).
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
    """Generate regression with feature interactions.

    y = x1 * x2 + sin(x3) + exp(-x4^2) + noise
    Tests ability to capture multiplicative interactions.
    """
    rng = np.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features) * 2.0
    y = (
        X[:, 0] * X[:, 1]
        + np.sin(X[:, 2])
        + np.exp(-(X[:, 3] ** 2))
    )
    y += noise * rng.randn(n_samples)
    # Rescale to reasonable range
    y = y / np.std(y)
    return X, y


def make_mixed_regression(
    n_samples: int = 1000,
    n_features: int = 20,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate regression with both smooth and step components.

    y = sin(x1) + I(x2 > 0) + x3^2 + noise
    Tests ability to handle mixed function types.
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

    def __init__(self):
        self.results: List[Dict[str, object]] = []

    def add(
        self,
        model_name: str,
        dataset: str,
        metrics: Dict[str, float],
        params: Optional[Dict[str, object]] = None,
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
        entry: Dict[str, object] = {
            "model": model_name,
            "dataset": dataset,
            **metrics,
        }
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
        # Group by dataset and model, show RMSE
        summary_cols = [c for c in df.columns if c not in ("model", "dataset", "params")]
        return df.groupby(["dataset", "model"])[summary_cols].mean().to_string()

    def save(self, path: str) -> None:
        """Save results to CSV."""
        self.to_dataframe().to_csv(path, index=False)


# ======================================================================
# Aliases (compatibility with experiment scripts)
# ======================================================================

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Alias for regression_metrics."""
    return regression_metrics(y_true, y_pred)


def train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simple train/test split (no separate validation set).

    Parameters
    ----------
    X : ndarray
        Features.
    y : ndarray
        Targets.
    test_size : float, default=0.2
        Fraction for test set.
    seed : int, default=42
        Random seed.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_size, random_state=seed)


# ======================================================================
# 1D Synthetic Functions
# ======================================================================

def _make_linear_1d(
    n_samples: int = 500,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = sin(x) + linear trend."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (n_samples, 1))
    y_clean = 0.5 * X[:, 0] + np.sin(X[:, 0])
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


def _make_smooth_1d(
    n_samples: int = 500,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = sin(x) + cos(2x)."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (n_samples, 1))
    y_clean = np.sin(X[:, 0]) + 0.5 * np.cos(2 * X[:, 0])
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


def _make_step_1d(
    n_samples: int = 500,
    noise: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step function with 3 levels."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, (n_samples, 1))
    y_clean = np.zeros(n_samples)
    y_clean[X[:, 0] < -1] = -1.0
    y_clean[(X[:, 0] >= -1) & (X[:, 0] < 1)] = 0.0
    y_clean[X[:, 0] >= 1] = 1.0
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


SYNTHETIC_FUNCTIONS: Dict[str, Callable] = {
    "linear_1d": _make_linear_1d,
    "smooth_1d": _make_smooth_1d,
    "step_1d": _make_step_1d,
}


# ======================================================================
# Plotting Helpers
# ======================================================================

def plot_1d_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_clean: np.ndarray,
    predictions: Dict[str, np.ndarray],
    save_path: str,
    title: str = "GNW Comparison",
) -> None:
    """Plot 1D regression comparison.

    Parameters
    ----------
    X_train : ndarray of shape (n_train, 1)
    y_train : ndarray of shape (n_train,)
    X_test : ndarray of shape (n_test, 1)
    y_test : ndarray of shape (n_test,)
    y_clean : ndarray of shape (n_test,)
        Ground truth (noiseless) function values.
    predictions : dict mapping model_name -> ndarray
        Predictions on test set.
    save_path : str
        Path to save figure.
    title : str, default='GNW Comparison'
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sort_idx = np.argsort(X_test[:, 0])
    X_sorted = X_test[sort_idx, 0]
    y_clean_sorted = y_clean[sort_idx]

    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4), squeeze=False)
    ax = axes[0]

    for i, (name, y_pred) in enumerate(predictions.items()):
        ax = axes[0][i] if n_models > 1 else axes[0][0]
        ax.scatter(X_train, y_train, s=8, alpha=0.3, label="Train", color="gray")
        ax.plot(X_sorted, y_clean_sorted, "k--", label="True", linewidth=2)
        y_pred_sorted = y_pred[sort_idx]
        ax.plot(X_sorted, y_pred_sorted, "-", label=name, linewidth=2)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved -> {save_path}")


def plot_ablation(
    results: Dict[str, Dict[str, float]],
    xlabel: str,
    save_path: str,
    title: str = "Ablation",
) -> None:
    """Plot ablation results as a bar chart.

    Parameters
    ----------
    results : dict mapping label -> {'rmse': ..., 'r2': ...}
    xlabel : str
        Label for x-axis.
    save_path : str
        Path to save figure.
    title : str
        Plot title.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(results.keys())
    rmses = [results[l]["rmse"] for l in labels]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    bars = ax.bar(range(len(labels)), rmses, color="steelblue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("RMSE")
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    # Annotate values on bars
    for bar, rmse in zip(bars, rmses):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{rmse:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved -> {save_path}")
