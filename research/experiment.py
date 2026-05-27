"""
experiment.py  —  GNW Model Training, Evaluation & Ablation
===========================================================

Pipelines:
  1. Synthetic data generation (4 functional regimes)
  2. Single-fold training / evaluation with Q·K·V diagnostics
  3. Cross-validation: GBDT vs GNW-KRR vs GNW-MLP
  4. Q·K·V attention visualization
  5. Real-world dataset benchmark
"""

from __future__ import annotations

import json
import os
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from scipy.stats import spearmanr
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from model import (
    GNWHybridRegressor,
    KRRValueHead,
    MLPValueHead,
    TreeKernelGeometry,
    region_bias_diagnostic,
    train_gbdt_baseline,
)

warnings.filterwarnings("ignore", category=UserWarning)

sns.set_theme(style="whitegrid", font_scale=0.9)
OUT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = OUT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════
#  Data Generation
# ═══════════════════════════════════════════════════════════

def make_synthetic_data(
    n_train: int = 2000,
    n_test: int = 500,
    n_features: int = 20,
    noise: float = 0.1,
    dataset_id: int = 0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Generate synthetic regression data with different functional regimes.

    Parameters
    ----------
    dataset_id : int
        0 — Linear + interactions       (baseline)
        1 — Piecewise constant          (tree-friendly, step functions)
        2 — Smooth non-linear           (sin / cos / rational)
        3 — High-order sparse signal    (3-way interaction, few features)
    """
    rng = np.random.RandomState(seed)
    X_tr = rng.randn(n_train, n_features)
    X_te = rng.randn(n_test, n_features)

    descriptions = {
        0: "Linear + pairwise interactions",
        1: "Piecewise constant (tree-friendly)",
        2: "Smooth non-linear (sin/cos/rational)",
        3: "High-order interactions + sparse signal",
    }

    if dataset_id == 0:
        y_tr = (2.0 * X_tr[:, 0] + 1.5 * X_tr[:, 1]
                + 0.8 * X_tr[:, 2] * X_tr[:, 3]
                + 0.5 * X_tr[:, 4] ** 2)
        y_te = (2.0 * X_te[:, 0] + 1.5 * X_te[:, 1]
                + 0.8 * X_te[:, 2] * X_te[:, 3]
                + 0.5 * X_te[:, 4] ** 2)

    elif dataset_id == 1:
        # Piecewise constant: thresholds from training data only
        y_tr = np.zeros(n_train)
        y_te = np.zeros(n_test)
        for i in range(min(5, n_features)):
            q = np.percentile(X_tr[:, i], [33, 67])
            y_tr += np.select(
                [X_tr[:, i] < q[0],
                 (X_tr[:, i] >= q[0]) & (X_tr[:, i] < q[1]),
                 X_tr[:, i] >= q[1]],
                [0.0, 1.0, 2.5]
            )
            # Apply same thresholds from training to test
            y_te += np.select(
                [X_te[:, i] < q[0],
                 (X_te[:, i] >= q[0]) & (X_te[:, i] < q[1]),
                 X_te[:, i] >= q[1]],
                [0.0, 1.0, 2.5]
            )

    elif dataset_id == 2:
        y_tr = (np.sin(2 * X_tr[:, 0]) + 0.5 * np.cos(3 * X_tr[:, 1])
                + 0.3 * X_tr[:, 2] / (1 + X_tr[:, 3] ** 2 + 1e-8)
                + 0.2 * np.tanh(X_tr[:, 4]))
        y_te = (np.sin(2 * X_te[:, 0]) + 0.5 * np.cos(3 * X_te[:, 1])
                + 0.3 * X_te[:, 2] / (1 + X_te[:, 3] ** 2 + 1e-8)
                + 0.2 * np.tanh(X_te[:, 4]))

    elif dataset_id == 3:
        # Sparse signal: only 3 of n_features matter, with 3-way interaction
        y_tr = (2.0 * np.sin(X_tr[:, 0] * X_tr[:, 1] * X_tr[:, 2])
                + 1.0 * np.abs(X_tr[:, 0]))
        y_te = (2.0 * np.sin(X_te[:, 0] * X_te[:, 1] * X_te[:, 2])
                + 1.0 * np.abs(X_te[:, 0]))

    else:
        raise ValueError(f"Unknown dataset_id={dataset_id}")

    # Standardize & add noise
    y_tr = (y_tr - y_tr.mean()) / max(y_tr.std(), 1e-8)
    y_te = (y_te - y_te.mean()) / max(y_te.std(), 1e-8)
    y_tr += noise * rng.randn(n_train)
    y_te += noise * rng.randn(n_test)

    return X_tr, y_tr, X_te, y_te, descriptions[dataset_id]


_REAL_DATA_REGISTRY = {
    "diabetes": (load_diabetes, "regression"),
    "california": (fetch_california_housing, "regression"),
}


def load_real_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, str]:
    """Load a real regression dataset.

    Supported: ``"diabetes"``, ``"california"``.
    """
    loader, _ = _REAL_DATA_REGISTRY[name]
    data = loader(return_X_y=True)
    return data[0], data[1], name


# ═══════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Return a dict of regression metrics."""
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


# ═══════════════════════════════════════════════════════════
#  Cross-validation
# ═══════════════════════════════════════════════════════════

def run_cv(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    n_repeats: int = 3,
    gbdt_params: Optional[Dict] = None,
    krr_alpha: float = 1.0,
    mlp_params: Optional[Dict] = None,
    device: str = "cpu",
    seed: int = 42,
) -> pd.DataFrame:
    """Repeated k-fold CV comparing GBDT baseline, GNW-KRR, GNW-MLP.

    Returns
    -------
    DataFrame with columns:
        fold, repeat, method, rmse, mae, r2, spearman
    """
    rows = []
    base_kw = dict(gbdt_params=gbdt_params, device=device)

    for rep in range(n_repeats):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed + rep * 100)

        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]

            # ── GBDT baseline ──
            gbdt = train_gbdt_baseline(X_tr, y_tr, params=gbdt_params)
            pred_gbdt = gbdt.predict(X_val)
            met = compute_metrics(y_val, pred_gbdt)
            rows.append({"fold": fold, "repeat": rep, "method": "GBDT", **met})

            # ── GNW-KRR ──
            model_krr = GNWHybridRegressor(
                value_head="krr", krr_alpha=krr_alpha, **base_kw
            )
            model_krr.fit(X_tr, y_tr)
            pred_krr = model_krr.predict(X_val)
            met = compute_metrics(y_val, pred_krr)
            rows.append(
                {"fold": fold, "repeat": rep, "method": "GNW-KRR", **met}
            )

            # ── GNW-MLP ──
            model_mlp = GNWHybridRegressor(
                value_head="mlp", mlp_params=mlp_params, **base_kw
            )
            model_mlp.fit(X_tr, y_tr)
            pred_mlp = model_mlp.predict(X_val)
            met = compute_metrics(y_val, pred_mlp)
            rows.append(
                {"fold": fold, "repeat": rep, "method": "GNW-MLP", **met}
            )

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════
#  Q·K·V Attention Visualization
# ═══════════════════════════════════════════════════════════

def plot_attention(
    model: GNWHybridRegressor,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: Path,
):
    """Visualize the Q·K·V attention matrix and its properties.

    Produces a 2×2 panel:
      - Attention matrix (heatmap of test→train weights)
      - Row-wise entropy (how diffuse/peaked attention is per sample)
      - Number of training samples attended to (non-zero weight)
      - Correlation between weight and target similarity
    """
    attn_weights = model.get_attention_weights(X_test)
    n_test, n_train = attn_weights.shape

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # ── Panel A: attention heatmap (subset) ──
    subset_n = min(50, n_test, n_train)
    ax = axes[0, 0]
    im = ax.imshow(
        attn_weights[:subset_n, :subset_n],
        aspect="auto",
        cmap="YlOrRd",
        vmin=0,
    )
    ax.set_xlabel("Training samples (K)")
    ax.set_ylabel("Test samples (Q)")
    ax.set_title(f"Q·K·V Attention Weights\n({subset_n}×{subset_n} subset)")
    plt.colorbar(im, ax=ax, shrink=0.6)

    # ── Panel B: attention entropy per test sample ──
    ax = axes[0, 1]
    eps = 1e-15
    entropy = -np.sum(
        attn_weights * np.log(attn_weights + eps), axis=1
    )
    ax.hist(entropy, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax.axvline(
        np.log(n_train), color="red", linestyle="--", linewidth=1,
        label=f"Uniform (max): {np.log(n_train):.2f}"
    )
    ax.axvline(
        entropy.mean(), color="green", linestyle="--", linewidth=1,
        label=f"Mean: {entropy.mean():.2f}"
    )
    ax.set_xlabel("Attention entropy (nats)")
    ax.set_ylabel("Count")
    ax.set_title("Attention Entropy Distribution\n(lower = more peaked)")
    ax.legend(fontsize=8)

    # ── Panel C: number of training samples attended to ──
    ax = axes[1, 0]
    n_attended = (attn_weights > 1e-6).sum(axis=1)
    ax.hist(n_attended, bins=30, color="darkorange", edgecolor="white", alpha=0.8)
    ax.axvline(
        n_attended.mean(), color="green", linestyle="--",
        label=f"Mean: {n_attended.mean():.1f}"
    )
    ax.set_xlabel("Training samples with weight > 1e-6")
    ax.set_ylabel("Count")
    ax.set_title(f"Effective attention span\n(of {n_train} training samples)")
    ax.legend(fontsize=8)

    # ── Panel D: attention concentration — Gini-style plot ──
    ax = axes[1, 1]
    # For each test sample, compute the cumulative attention mass
    # ordered by descending weight. Shows how concentrated the attention is.
    cum_weights = []
    for i in range(min(200, n_test)):
        w_sorted = np.sort(attn_weights[i])[::-1]
        cum = np.cumsum(w_sorted)
        cum_weights.append(cum)
    cum_weights = np.array(cum_weights)  # (n_samples, n_train)

    # Plot mean cumulative curve with error bands
    mean_cum = cum_weights.mean(axis=0)
    std_cum = cum_weights.std(axis=0)
    x_vals = np.arange(1, mean_cum.shape[0] + 1)

    # Only plot first 200 training samples
    plot_n = min(200, n_train)
    ax.plot(x_vals[:plot_n], mean_cum[:plot_n], color="teal", linewidth=2)
    ax.fill_between(
        x_vals[:plot_n],
        (mean_cum - std_cum)[:plot_n],
        (mean_cum + std_cum)[:plot_n],
        color="teal", alpha=0.15,
    )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_xlabel("Number of training samples (sorted by weight)")
    ax.set_ylabel("Cumulative attention mass")
    ax.set_title("Attention Concentration\n(steeper = more focused)")
    ax.set_xlim(0, plot_n)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Attention matrix → {save_path}")


# ═══════════════════════════════════════════════════════════
#  Ablation Study
# ═══════════════════════════════════════════════════════════

class AblationStudy:
    """Systematic comparison of value heads across dataset regimes.

    Runs full CV on each synthetic dataset type, collects metrics,
    diagnostics, and produces a recommendation.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.results: List[pd.DataFrame] = []
        self.diagnostics: List[Dict] = []
        self.dataset_names: List[str] = []

    def run(self) -> pd.DataFrame:
        """Execute the ablation across all configured datasets.

        Returns a combined DataFrame.
        """
        cfg = self.config
        n_datasets = cfg["data"]["n_datasets"]
        n_train = cfg["data"]["n_train"]

        for ds_id in range(n_datasets):
            X, y, _, _, desc = make_synthetic_data(
                n_train=n_train,
                n_test=cfg["data"]["n_test"],
                n_features=cfg["data"]["n_features"],
                noise=cfg["data"]["noise_level"],
                dataset_id=ds_id,
                seed=cfg["experiment"]["random_seed"],
            )

            # Full dataset CV
            df_cv = run_cv(
                X,
                y,
                n_folds=cfg["experiment"]["n_folds"],
                n_repeats=cfg["experiment"]["n_repeats"],
                gbdt_params=cfg.get("gbdt"),
                krr_alpha=cfg["value_head_krr"]["alpha"],
                mlp_params=cfg.get("value_head_mlp"),
                device="cpu",
                seed=cfg["experiment"]["random_seed"],
            )
            df_cv["dataset_id"] = ds_id
            df_cv["dataset_desc"] = desc

            # Diagnostic: fit geometry once on full data
            geometry = TreeKernelGeometry(cfg.get("gbdt"))
            geometry.fit(X, y)
            diag = region_bias_diagnostic(geometry, y)
            diag["dataset_id"] = ds_id
            diag["dataset_desc"] = desc

            self.results.append(df_cv)
            self.diagnostics.append(diag)
            self.dataset_names.append(desc)

            # Print fold-averaged results
            avg = df_cv.groupby("method")["rmse"].mean()
            print(
                f"  Dataset {ds_id} ({desc[:35]:<35s}):  "
                f"GBDT={avg.get('GBDT', 0):.4f}  "
                f"KRR={avg.get('GNW-KRR', 0):.4f}  "
                f"MLP={avg.get('GNW-MLP', 0):.4f}"
            )

        combined = pd.concat(self.results, ignore_index=True)
        self._save_results(combined)
        self._plot_results(combined)
        self._print_decisions()
        return combined

    def _save_results(self, df: pd.DataFrame):
        path = OUT_DIR / "results_ablation.csv"
        df.to_csv(path, index=False)
        print(f"\n  [Saved] {path}")

        diag_path = OUT_DIR / "diagnostics.json"
        with open(diag_path, "w") as f:
            json.dump(self.diagnostics, f, indent=2)
        print(f"  [Saved] {diag_path}")

    def _plot_results(self, df: pd.DataFrame):
        """Generate summary plots."""

        # ── RMSE & R² bar plots ──
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, metric in zip(axes, ["rmse", "r2"]):
            summary = (
                df.groupby(["dataset_desc", "method"])[metric]
                .agg(["mean", "std"])
                .reset_index()
            )
            palettes = {"GBDT": "#4878d0", "GNW-KRR": "#ee854a", "GNW-MLP": "#6acc64"}
            sns.barplot(
                data=summary,
                x="dataset_desc",
                y="mean",
                hue="method",
                palette=palettes,
                ax=ax,
            )
            # Error bars
            bar_positions = list(range(len(summary["dataset_desc"].unique())))
            bar_width = 0.25
            for i, ((_, row), offset) in enumerate(
                zip(summary.iterrows(), [-bar_width, 0, bar_width] * 4)
            ):
                pass  # error bars handled via pointplot below
            ax.set_title(f"{metric.upper()} by dataset and method")
            ax.set_xlabel("")
            if metric == "r2":
                ax.axhline(0, color="gray", linestyle="--", linewidth=0.5)
            ax.tick_params(axis="x", rotation=15)

        plt.tight_layout()
        path = OUT_DIR / "ablation_rmse_r2.png"
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  [Plot] {path}")

        # ── Per-dataset detail ──
        for ds_name in df["dataset_desc"].unique():
            sub = df[df["dataset_desc"] == ds_name]
            fig, ax = plt.subplots(figsize=(6, 4))
            palettes = {"GBDT": "#4878d0", "GNW-KRR": "#ee854a", "GNW-MLP": "#6acc64"}
            sns.boxplot(data=sub, x="method", y="rmse", palette=palettes, ax=ax)
            ax.set_title(f"{ds_name}  —  RMSE distribution")
            plt.tight_layout()
            safe_name = (
                re.sub(r"[^a-zA-Z0-9_]+", "_", ds_name).strip("_")[:60]
            )
            path = OUT_DIR / f"ablation_detail_{safe_name}.png"
            plt.savefig(path, dpi=150)
            plt.close()

        # ── Diagnostics panel ──
        if self.diagnostics:
            diag_df = pd.DataFrame(self.diagnostics)
            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            for ax, col in zip(
                axes,
                [
                    "mean_within_leaf_var",
                    "r2_leaf_mean",
                    "median_leaf_size",
                ],
            ):
                ax.barh(range(len(diag_df)), diag_df[col])
                ax.set_yticks(range(len(diag_df)))
                ax.set_yticklabels(
                    [d[:30] for d in diag_df["dataset_desc"]], fontsize=8
                )
                ax.set_title(col)
            plt.tight_layout()
            path = OUT_DIR / "diagnostics_panel.png"
            plt.savefig(path, dpi=150)
            plt.close()
            print(f"  [Plot] {path}")

    def _print_decisions(self):
        """Print diagnostic-driven value-head recommendation for each dataset."""
        print("\n" + "=" * 65)
        print("  Value-head diagnosis (based on region bias diagnostic)")
        print("=" * 65)
        for diag in self.diagnostics:
            ds = diag["dataset_desc"]
            wv = diag["mean_within_leaf_var"]
            r2_lm = diag["r2_leaf_mean"]
            med_sz = diag["median_leaf_size"]

            if r2_lm > 0.85 and wv < 0.5:
                recommend = (
                    "KRR  (low intra-leaf variance → linear in kernel sufficient)"
                )
            elif r2_lm < 0.6 or wv > 1.0:
                recommend = (
                    "MLP  (high intra-leaf variance → non-linear value fn needed)"
                )
            else:
                recommend = "Tied — both viable; KRR preferred for parsimony"

            print(f"\n  Dataset: {ds}")
            print(f"    R²(leaf mean)      = {r2_lm:.3f}")
            print(f"    Mean within-leaf σ² = {wv:.3f}")
            print(f"    Median leaf size    = {med_sz}")
            print(f"    → Recommend: {recommend}")


# ═══════════════════════════════════════════════════════════
#  Single-run demo
# ═══════════════════════════════════════════════════════════

def demo_single_run(config: Dict):
    """Train and compare on one dataset with full diagnostics.

    Includes Q·K·V attention visualization.
    """
    seed = config["experiment"]["random_seed"]

    # Use dataset 0 (linear + interactions)
    X, y, X_te, y_te, desc = make_synthetic_data(
        n_train=config["data"]["n_train"],
        n_test=config["data"]["n_test"],
        n_features=config["data"]["n_features"],
        noise=config["data"]["noise_level"],
        dataset_id=0,
        seed=seed,
    )

    print(f"\n{'─' * 60}")
    print(f"  Demo dataset: {desc}")
    print(f"{'─' * 60}")
    print(
        f"  Train: {X.shape[0]:,}  |  Test: {X_te.shape[0]:,}  "
        f"|  Features: {X.shape[1]}"
    )

    # ── GBDT baseline ──
    gbdt = train_gbdt_baseline(X, y, params=config.get("gbdt"))
    pred_gbdt = gbdt.predict(X_te)
    met_gbdt = compute_metrics(y_te, pred_gbdt)

    # ── GNW-KRR ──
    model_krr = GNWHybridRegressor(
        gbdt_params=config.get("gbdt"),
        value_head="krr",
        krr_alpha=config["value_head_krr"]["alpha"],
    )
    model_krr.fit(X, y)
    pred_krr = model_krr.predict(X_te)
    met_krr = compute_metrics(y_te, pred_krr)

    # KRR with explicit attention form (should match standard predict)
    pred_krr_att = model_krr.predict(
        X_te, attention_form=True, temperature=0.0
    )
    met_krr_att = compute_metrics(y_te, pred_krr_att)

    # ── GNW-MLP ──
    model_mlp = GNWHybridRegressor(
        gbdt_params=config.get("gbdt"),
        value_head="mlp",
        mlp_params=config.get("value_head_mlp"),
    )
    model_mlp.fit(X, y)
    pred_mlp = model_mlp.predict(X_te)
    met_mlp = compute_metrics(y_te, pred_mlp)

    # ── Diagnostics ──
    geometry = model_krr.geometry_
    diag = region_bias_diagnostic(geometry, y)

    # ── Report ──
    print(
        f"\n  {'Method':<15}  {'RMSE':<8} {'MAE':<8} {'R²':<8} {'Spearman':<8}"
    )
    print(f"  {'─' * 47}")
    for name, m in [
        ("GBDT", met_gbdt),
        ("GNW-KRR", met_krr),
        ("GNW-KRR (Q·K·V)", met_krr_att),
        ("GNW-MLP", met_mlp),
    ]:
        print(
            f"  {name:<15}  {m['rmse']:<8.4f} {m['mae']:<8.4f} "
            f"{m['r2']:<8.4f} {m['spearman']:<8.4f}"
        )

    print(f"\n  Diagnostics:")
    print(f"    Within-leaf σ²        = {diag['mean_within_leaf_var']:.4f}")
    print(f"    R²(leaf mean)         = {diag['r2_leaf_mean']:.4f}")
    print(f"    Median leaf size      = {diag['median_leaf_size']}")
    print(f"    Leaves used           = {diag['n_leaves_used']:,}")

    summ = model_krr.summary()
    print(
        f"\n  Geometry: {summ['n_trees']} trees, "
        f"{summ['total_leaves']} total leaves"
    )

    # ── Scatter plot ──
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, pred, met) in zip(
        axes,
        [
            ("GBDT", pred_gbdt, met_gbdt),
            ("GNW-KRR", pred_krr, met_krr),
            ("GNW-MLP", pred_mlp, met_mlp),
        ],
    ):
        ax.scatter(y_te, pred, alpha=0.5, s=12)
        lims = [
            min(y_te.min(), pred.min()),
            max(y_te.max(), pred.max()),
        ]
        ax.plot(lims, lims, "k--", linewidth=0.8)
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")
        ax.set_title(f"{name}   RMSE = {met['rmse']:.4f}")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal")

    plt.tight_layout()
    path = OUT_DIR / "demo_scatter.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\n  [Plot] {path}")

    # ── Attention visualization ──
    print(f"\n  Generating Q·K·V attention visualization...")
    plot_attention(model_krr, X_te, y_te, OUT_DIR / "attention_matrix.png")

    # ── Verify Q·K·V equivalence ──
    max_diff = np.max(np.abs(pred_krr - pred_krr_att))
    print(f"\n  Q·K·V equivalence check:")
    print(
        f"    max|KRR_predict - Q·K·V_predict| = {max_diff:.2e}"
    )
    assert max_diff < 1e-10, (
        f"Q·K·V formulation diverges from KRR predict! diff={max_diff}"
    )
    print("    ✓ KRR_predict ≡ Q·K·V_predict (zero-temperature attention)")

    return {
        "gbdt": met_gbdt,
        "krr": met_krr,
        "krr_attention": met_krr_att,
        "mlp": met_mlp,
        "diagnostics": diag,
        "summary": summ,
    }


# ═══════════════════════════════════════════════════════════
#  Real-data benchmark
# ═══════════════════════════════════════════════════════════

def run_real_data_benchmark(config: Dict):
    """Run CV on real-world datasets (California Housing, Diabetes)."""
    print(f"\n{'═' * 65}")
    print("  Real-data benchmark")
    print(f"{'═' * 65}")

    results = []

    for ds_name in ["diabetes", "california"]:
        X, y, _ = load_real_dataset(ds_name)
        print(f"\n  Dataset: {ds_name}  ({X.shape[0]} samples, "
              f"{X.shape[1]} features)")

        df_cv = run_cv(
            X,
            y,
            n_folds=config["experiment"]["n_folds"],
            n_repeats=1,  # single repeat for speed
            gbdt_params=config.get("gbdt"),
            krr_alpha=config["value_head_krr"]["alpha"],
            mlp_params=config.get("value_head_mlp"),
            device="cpu",
            seed=config["experiment"]["random_seed"],
        )
        df_cv["dataset"] = ds_name
        results.append(df_cv)

        avg = df_cv.groupby("method")["rmse"].agg(["mean", "std"])
        for method in ["GBDT", "GNW-KRR", "GNW-MLP"]:
            if method in avg.index:
                m, s = avg.loc[method, "mean"], avg.loc[method, "std"]
                print(f"    {method:<12}  RMSE = {m:.4f} ± {s:.4f}")

    combined = pd.concat(results, ignore_index=True)
    path = RESULTS_DIR / "real_data_benchmark.csv"
    combined.to_csv(path, index=False)
    print(f"\n  [Saved] {path}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {"GBDT": "#4878d0", "GNW-KRR": "#ee854a", "GNW-MLP": "#6acc64"}
    sns.boxplot(
        data=combined, x="dataset", y="rmse", hue="method", palette=palette, ax=ax
    )
    ax.set_title("Real-data benchmark: RMSE by method")
    plt.tight_layout()
    path = RESULTS_DIR / "real_data_benchmark.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Plot] {path}")

    return combined


# ═══════════════════════════════════════════════════════════
#  Main entry point
# ═══════════════════════════════════════════════════════════

def main():
    config_path = OUT_DIR / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    print("═" * 65)
    print("  GNW Hybrid Model — Research Pipeline")
    print("  Generalized Nadaraya-Watson + Tree-based Q·K·V Attention")
    print("═" * 65)

    # Phase 1 — Single-run demo
    print("\n◆ Phase 1: Single-run demo\n")
    demo_single_run(config)

    # Phase 2 — Ablation study (synthetic data)
    print("\n\n◆ Phase 2: Ablation study (synthetic data)\n")
    study = AblationStudy(config)
    study.run()

    # Phase 3 — Real-data benchmark
    print("\n\n◆ Phase 3: Real-data benchmark\n")
    run_real_data_benchmark(config)

    print("\n" + "═" * 65)
    print("  All experiments complete.")
    print("═" * 65)


if __name__ == "__main__":
    main()
