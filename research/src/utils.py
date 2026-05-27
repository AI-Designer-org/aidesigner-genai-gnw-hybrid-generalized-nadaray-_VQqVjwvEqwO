"""
Utilities — synthetic data generation, evaluation metrics, plotting.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from typing import Callable, Optional, Tuple
import os


# ======================================================================
# Synthetic Data
# ======================================================================

def make_smooth_1d(n_samples: int = 500, noise: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = sin(2πx) + ε  on [0, 1]."""
    rng = np.random.RandomState(seed)
    X = np.linspace(0, 1, n_samples) + rng.randn(n_samples) * 0.02
    X = np.clip(X, 0, 1)
    rng.shuffle(X)
    X = X.reshape(-1, 1)
    y = np.sin(2 * np.pi * X.ravel()) + noise * rng.randn(n_samples)
    return X, y, np.sin(2 * np.pi * X.ravel())


def make_step_1d(n_samples: int = 500, noise: float = 0.05, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Step function with three discontinuities."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, 1, n_samples).reshape(-1, 1)
    X_sorted = np.sort(X, axis=0)
    y_clean = np.where(X_sorted.ravel() < 0.3, 0.0,
                       np.where(X_sorted.ravel() < 0.6, 1.0,
                                np.where(X_sorted.ravel() < 0.85, 0.5, 1.5)))
    y = y_clean + noise * rng.randn(n_samples)
    return X_sorted, y, y_clean


def make_smooth_2d(n_samples: int = 1000, noise: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y = x1² + sin(x2) + ε  on [-2, 2]²."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2, 2, (n_samples, 2))
    y_clean = X[:, 0] ** 2 + np.sin(X[:, 1])
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


def make_mixed_2d(n_samples: int = 1000, noise: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mixed smooth + step: piecewise with smooth region."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-2, 2, (n_samples, 2))
    r = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)
    y_clean = np.where(r < 1.0, np.sin(np.pi * r), 1.0 / (1.0 + r))
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


def make_linear_1d(n_samples: int = 500, noise: float = 0.1, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simple linear function for sanity check."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-3, 3, n_samples).reshape(-1, 1)
    y_clean = 2.0 * X.ravel() + 1.0
    y = y_clean + noise * rng.randn(n_samples)
    return X, y, y_clean


SYNTHETIC_FUNCTIONS = {
    "smooth_1d": make_smooth_1d,
    "step_1d": make_step_1d,
    "smooth_2d": make_smooth_2d,
    "mixed_2d": make_mixed_2d,
    "linear_1d": make_linear_1d,
}


# ======================================================================
# Evaluation
# ======================================================================

def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return RMSE and R² for a prediction."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_val_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified (for classification) or random split."""
    return train_test_split(X, y, test_size=test_size, random_state=seed)


# ======================================================================
# Plotting
# ======================================================================

def plot_1d_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_clean: np.ndarray,
    predictions: dict,
    save_path: str,
    title: str = "GNW — 1D Regression Comparison",
):
    """Plot 1D predictions from multiple models against ground truth."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort test points for clean lines
    idx = np.argsort(X_test.ravel())
    Xs = X_test.ravel()[idx]

    # Ground truth
    ax.plot(Xs, y_clean.ravel()[idx], "k--", label="Ground truth", linewidth=2, alpha=0.8)

    # Training points
    ax.scatter(X_train.ravel(), y_train, c="grey", s=10, alpha=0.3, label="Train points")

    # Predictions
    colors = plt.cm.tab10(np.linspace(0, 1, len(predictions)))
    for (name, y_pred), color in zip(predictions.items(), colors):
        ax.plot(Xs, y_pred.ravel()[idx], label=name, linewidth=1.8, color=color)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_2d_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    predictions: dict,
    save_path: str,
    title: str = "GNW — 2D Regression Comparison",
):
    """Scatter-plot predictions for 2D inputs (color = predicted value)."""
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(4 * (n_models + 1), 4),
                             subplot_kw=dict(projection="3d"))

    # Ground truth
    ax = axes[0]
    sc = ax.scatter(X_test[:, 0], X_test[:, 1], y_train[:len(X_test)],
                    c=y_train[:len(X_test)], cmap="viridis", s=8, alpha=0.6)
    ax.set_title("Ground truth")
    fig.colorbar(sc, ax=ax, shrink=0.5)

    for ax_i, (name, y_pred) in zip(axes[1:], predictions.items()):
        sc = ax_i.scatter(X_test[:, 0], X_test[:, 1], y_pred,
                          c=y_pred, cmap="viridis", s=8, alpha=0.6)
        ax_i.set_title(name)
        fig.colorbar(sc, ax=ax_i, shrink=0.5)

    fig.suptitle(title, fontsize=12)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")


def plot_ablation(
    results: dict,
    x_label: str,
    save_path: str,
    title: str = "Ablation Study",
    metric: str = "rmse",
):
    """Bar chart comparing ablations."""
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    values = [r[metric] for r in results.values()]
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))

    bars = ax.bar(names, values, color=colors, edgecolor="grey", linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.02,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel(x_label)
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.3)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved → {save_path}")
