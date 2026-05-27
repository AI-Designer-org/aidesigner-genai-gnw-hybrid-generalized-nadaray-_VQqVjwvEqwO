"""
train.py  —  GNW Operator Experimental Validation
==================================================

Runs a full suite of experiments to validate the GNW hybrid architecture:

  Exp 1  —  Synthetic regression (Friedman #1, linear)
  Exp 2  —  California housing (5-fold cross-validation)
  Exp 3  —  Ablation: effect of tree depth on GNW vs GBDT
  Exp 4  —  Tree kernel similarity analysis
  Exp 5  —  Prediction breakdown: GNW vs GBDT vs value-head-only
  Exp 6  —  Value head comparison: KRR vs MLP on leaf embeddings

All figures are saved to ``figures/`` and result tables are printed to stdout.
"""

from __future__ import annotations

import os
import warnings

import lightgbm as lgb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import (
    fetch_california_housing,
    load_diabetes,
    make_friedman1,
    make_regression,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from model import (
    GNWHybridRegressor,
    MLPValueHead,
    region_bias_diagnostic,
    train_gbdt_baseline,
    TreeKernelGeometry,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

matplotlib.use("Agg")
sns.set_style("whitegrid")

RESULTS_DIR = "/artifacts/j__VQqVjwvEqwO/work/research"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 1 — Synthetic Regression Tasks
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_synthetic():
    """Compare GNW, GBDT, KRR, and RF on synthetic data."""
    print("=" * 70)
    print("EXPERIMENT 1: Synthetic Regression")
    print("=" * 70)

    datasets = {
        "Friedman #1 (n=2000, d=10)": make_friedman1(
            n_samples=2000, n_features=10, noise=0.1, random_state=42
        ),
        "Linear (n=1000, d=30, noise=0.2)": make_regression(
            n_samples=1000, n_features=30, noise=0.2, random_state=42
        ),
    }

    all_rows = []

    for ds_name, (X, y) in datasets.items():
        print(f"\n  --- {ds_name} ---")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        # ── Baselines ──────────────────────────────────────────────────────
        # 1. Raw GBDT
        gbdt = lgb.LGBMRegressor(
            n_estimators=200, max_depth=5, num_leaves=31,
            min_child_samples=10, reg_lambda=0.1, random_state=42, verbosity=-1
        )
        gbdt.fit(X_train, y_train)
        pred_gbdt = gbdt.predict(X_test)

        # 2. KRR on raw features
        krr = KernelRidge(alpha=1.0, kernel="rbf")
        krr.fit(X_tr_s, y_train)
        pred_krr = krr.predict(X_te_s)

        # 3. Ridge regression
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_tr_s, y_train)
        pred_ridge = ridge.predict(X_te_s)

        # ── GNW models ─────────────────────────────────────────────────────
        # 4. GNW-KRR
        gnw_krr = GNWHybridRegressor(
            gbdt_params=dict(
                n_estimators=200, max_depth=5, num_leaves=31,
                min_child_samples=10, reg_lambda=0.1,
                random_state=42, verbosity=-1,
            ),
            value_head="krr",
            krr_alpha=0.5,
        )
        gnw_krr.fit(X_train, y_train)
        pred_gnw_krr = gnw_krr.predict(X_test)

        # 5. GNW-MLP
        gnw_mlp = GNWHybridRegressor(
            gbdt_params=dict(
                n_estimators=200, max_depth=5, num_leaves=31,
                min_child_samples=10, reg_lambda=0.1,
                random_state=42, verbosity=-1,
            ),
            value_head="mlp",
            mlp_params=dict(
                hidden_dims=(64, 32), activation="relu",
                learning_rate=1e-3, epochs=200, batch_size=64,
                weight_decay=1e-4, patience=20,
            ),
        )
        gnw_mlp.fit(X_train, y_train)
        pred_gnw_mlp = gnw_mlp.predict(X_test)

        # 6. Attention-form GNW (explicit Q·K·V, diagnostic)
        pred_gnw_attn = gnw_krr.predict(X_test, attention_form=True)

        # ── Collect ────────────────────────────────────────────────────────
        for label, pred in [
            ("GBDT (raw)", pred_gbdt),
            ("KRR (raw features)", pred_krr),
            ("Ridge (raw features)", pred_ridge),
            ("GNW-KRR", pred_gnw_krr),
            ("GNW-MLP", pred_gnw_mlp),
            ("GNW-KRR (attention form)", pred_gnw_attn),
        ]:
            row = dict(
                Dataset=ds_name,
                Model=label,
                RMSE=rmse(y_test, pred),
                MAE=mean_absolute_error(y_test, pred),
                R2=r2_score(y_test, pred),
            )
            all_rows.append(row)
            print(f"    {label:28s}  RMSE={row['RMSE']:.4f}  "
                  f"MAE={row['MAE']:.4f}  R²={row['R2']:.4f}")

    df = pd.DataFrame(all_rows)
    pivot = df.pivot_table(index="Dataset", columns="Model", values="RMSE")
    print("\n  RMSE summary:\n", pivot.round(4))
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 2 — California Housing (5-fold CV)
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_housing():
    """Real-world regression benchmark with 5-fold CV."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: California Housing (5-fold CV)")
    print("=" * 70)

    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}")

    all_rows = []
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X)):
        X_train, X_test = X[tr_idx], X[te_idx]
        y_train, y_test = y[tr_idx], y[te_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        # ── Models ─────────────────────────────────────────────────────────
        preds = {}

        # Raw GBDT
        gbdt_params = dict(
            n_estimators=200, max_depth=6, num_leaves=31,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=0.1, random_state=42 + fold, verbosity=-1,
        )
        gbdt = lgb.LGBMRegressor(**gbdt_params)
        gbdt.fit(X_train, y_train)
        preds["GBDT (raw)"] = gbdt.predict(X_test)

        # KRR on raw features
        krr = KernelRidge(alpha=0.5, kernel="rbf")
        krr.fit(X_tr_s, y_train)
        preds["KRR (raw features)"] = krr.predict(X_te_s)

        # Ridge
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_tr_s, y_train)
        preds["Ridge"] = ridge.predict(X_te_s)

        # GNW-KRR
        gnw_krr = GNWHybridRegressor(
            gbdt_params=gbdt_params, value_head="krr", krr_alpha=0.5,
        )
        gnw_krr.fit(X_train, y_train)
        preds["GNW-KRR"] = gnw_krr.predict(X_test)

        # GNW-MLP
        gnw_mlp = GNWHybridRegressor(
            gbdt_params=gbdt_params, value_head="mlp",
            mlp_params=dict(
                hidden_dims=(64, 32), activation="relu",
                learning_rate=1e-3, epochs=150, batch_size=128,
                weight_decay=1e-4, patience=15,
            ),
        )
        gnw_mlp.fit(X_train, y_train)
        preds["GNW-MLP"] = gnw_mlp.predict(X_test)

        # GNW-KRR attention form
        preds["GNW-KRR (attn)"] = gnw_krr.predict(X_test, attention_form=True)

        for model_name, pred in preds.items():
            all_rows.append(dict(
                Fold=fold, Model=model_name,
                RMSE=rmse(y_test, pred),
                MAE=mean_absolute_error(y_test, pred),
                R2=r2_score(y_test, pred),
            ))

    df = pd.DataFrame(all_rows)
    summary = df.groupby("Model").agg(
        RMSE=("RMSE", ["mean", "std"]),
        MAE=("MAE", ["mean", "std"]),
        R2=("R2", ["mean", "std"]),
    ).round(4)

    print("\n  5-fold CV summary (mean ± std):")
    print(summary.to_string())
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 3 — Tree Depth Ablation
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_depth_ablation():
    """Effect of tree depth on GNW vs GBDT."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Tree Depth Ablation")
    print("=" * 70)

    X, y = make_friedman1(n_samples=2000, n_features=10, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    depths = [2, 3, 4, 5, 6, 8, 10]
    rows = []

    for depth in depths:
        n_leaves = min(2 ** depth, 127)

        # GBDT baseline
        gbdt_params = dict(
            n_estimators=200, max_depth=depth, num_leaves=n_leaves,
            min_child_samples=10, reg_lambda=0.1,
            random_state=42, verbosity=-1,
        )
        gbdt = lgb.LGBMRegressor(**gbdt_params)
        gbdt.fit(X_train, y_train)

        # GNW-KRR
        gnw = GNWHybridRegressor(
            gbdt_params=gbdt_params, value_head="krr", krr_alpha=0.5,
        )
        gnw.fit(X_train, y_train)

        for label, pred_fn in [("GBDT", gbdt), ("GNW-KRR", gnw)]:
            yp = pred_fn.predict(X_test)
            rows.append(dict(Depth=depth, Model=label, RMSE=rmse(y_test, yp)))

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="Depth", columns="Model", values="RMSE")
    print("\n  RMSE by tree depth:\n", pivot.round(4))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in ["GBDT", "GNW-KRR"]:
        subset = df[df.Model == model]
        ax.plot(subset.Depth, subset.RMSE, marker="o", label=model)
    ax.set_xlabel("Tree depth")
    ax.set_ylabel("RMSE")
    ax.set_title("GNW vs GBDT — Effect of Tree Depth")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "ablation_depth.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/ablation_depth.png")

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 4 — Tree Kernel Similarity Analysis
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_kernel_analysis():
    """Analyse the tree kernel similarity structure."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Tree Kernel Similarity Analysis")
    print("=" * 70)

    X, y = make_friedman1(n_samples=800, n_features=10, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    gnw = GNWHybridRegressor(
        gbdt_params=dict(
            n_estimators=100, max_depth=4, num_leaves=15,
            min_child_samples=5, random_state=42, verbosity=-1,
        ),
        value_head="krr", krr_alpha=1.0,
    )
    gnw.fit(X_train, y_train)

    # Leaf statistics on test
    print("\n  Leaf embedding statistics (test set):")
    stats = gnw.geometry_.tree_kernel_precomputed(
        gnw.geometry_.transform(X_test)
    )
    print(f"    n_trees:       {gnw.geometry_.n_trees_}")
    print(f"    total_leaves:  {gnw.geometry_.total_leaves_}")

    # Kernel matrix: shared-leaf counts between test samples
    leaf_test = gnw.geometry_.transform(X_test)
    n_test = leaf_test.shape[0]
    K_test = np.zeros((n_test, n_test), dtype=np.float64)
    for t in range(gnw.geometry_.n_trees_):
        K_test += leaf_test[:, [t]] == leaf_test[:, t][None, :]

    triu_vals = K_test[np.triu_indices_from(K_test, k=1)]
    print(f"\n  Tree kernel statistics (test×test, {n_test} samples):")
    print(f"    Mean shared leaves: {triu_vals.mean():.2f} / "
          f"{gnw.geometry_.n_trees_} trees")
    print(f"    Std:                {triu_vals.std():.2f}")
    print(f"    Max:                {triu_vals.max():.2f}")
    print(f"    % zero pairs:       {(triu_vals == 0).mean() * 100:.1f}%")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.hist(triu_vals, bins=30, alpha=0.7, color="steelblue", edgecolor="white")
    ax.axvline(triu_vals.mean(), color="red", linestyle="--",
               label=f"Mean = {triu_vals.mean():.2f}")
    ax.set_xlabel("Number of shared leaves (tree kernel value)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Tree kernel distribution\n({gnw.geometry_.n_trees_} trees)")
    ax.legend()

    ax = axes[1]
    im = ax.imshow(K_test[:50, :50], cmap="viridis", aspect="auto")
    ax.set_title("Kernel matrix (first 50 test samples)")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Sample index")
    plt.colorbar(im, ax=ax, label="Shared leaves")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "tree_kernel_analysis.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/tree_kernel_analysis.png")

    return pd.DataFrame({
        "Metric": ["Mean", "Std", "Max", "% zero pairs"],
        "Value": [
            f"{triu_vals.mean():.2f}",
            f"{triu_vals.std():.2f}",
            f"{triu_vals.max():.2f}",
            f"{(triu_vals == 0).mean() * 100:.1f}%",
        ],
    })


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 5 — Prediction Breakdown
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_prediction_breakdown():
    """Break down GNW predictions vs GBDT and value-head-only."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 5: Prediction Breakdown")
    print("=" * 70)

    X, y = make_friedman1(n_samples=2000, n_features=10, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # GBDT baseline
    gbdt_params = dict(
        n_estimators=200, max_depth=5, num_leaves=31,
        min_child_samples=10, reg_lambda=0.1, random_state=42, verbosity=-1,
    )
    gbdt = lgb.LGBMRegressor(**gbdt_params)
    gbdt.fit(X_train, y_train)
    pred_gbdt = gbdt.predict(X_test)

    # GNW-KRR
    gnw = GNWHybridRegressor(
        gbdt_params=gbdt_params, value_head="krr", krr_alpha=0.5,
    )
    gnw.fit(X_train, y_train)

    pred_gnw = gnw.predict(X_test)
    pred_attn = gnw.predict(X_test, attention_form=True)

    # Value-head only (no attention aggregation — just V(φ(x)) directly)
    leaf_test = gnw.geometry_.transform(X_test)
    onehot_test = gnw.geometry_.to_onehot(leaf_test).toarray()
    # Use KRR predict on leaf features directly
    # Reconstruct KRR on leaf features
    leaf_train = gnw.geometry_.leaf_indices_train_
    onehot_train = gnw.geometry_.to_onehot(leaf_train).toarray()
    krr_leaf = KernelRidge(alpha=0.5, kernel="rbf")
    krr_leaf.fit(onehot_train, y_train)
    pred_value_only = krr_leaf.predict(onehot_test)

    # Diagnostics
    corr_gnw_gbdt = float(np.corrcoef(pred_gnw, pred_gbdt)[0, 1])
    corr_gnw_vonly = float(np.corrcoef(pred_gnw, pred_value_only)[0, 1])

    print(f"\n  Results:")
    print(f"    GNW RMSE:             {rmse(y_test, pred_gnw):.4f}")
    print(f"    GBDT RMSE:            {rmse(y_test, pred_gbdt):.4f}")
    print(f"    Value-only RMSE:      {rmse(y_test, pred_value_only):.4f}")
    print(f"    Attention-form RMSE:  {rmse(y_test, pred_attn):.4f}")
    print(f"    Corr(GNW, GBDT):      {corr_gnw_gbdt:.4f}")
    print(f"    Corr(GNW, ValueOnly): {corr_gnw_vonly:.4f}")

    # Attention weight diagnostics
    attn_weights = gnw.get_attention_weights(X_test)
    eff_neighbors = 1.0 / (attn_weights ** 2).sum(axis=1)
    print(f"    Mean effective neighbors: {eff_neighbors.mean():.1f}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    ax.scatter(y_test, pred_gnw, alpha=0.4, s=8, c="steelblue")
    lo, hi = y_test.min(), y_test.max()
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("True y")
    ax.set_ylabel("GNW Prediction")
    ax.set_title(f"GNW-KRR (RMSE={rmse(y_test, pred_gnw):.3f})")

    ax = axes[1]
    ax.scatter(y_test, pred_gbdt, alpha=0.4, s=8, c="darkorange")
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel("True y")
    ax.set_ylabel("GBDT Prediction")
    ax.set_title(f"GBDT (RMSE={rmse(y_test, pred_gbdt):.3f})")

    ax = axes[2]
    ax.scatter(pred_gbdt, pred_gnw, alpha=0.4, s=8, c="green")
    ax.set_xlabel("GBDT Prediction")
    ax.set_ylabel("GNW Prediction")
    ax.set_title(f"Correlation: {corr_gnw_gbdt:.4f}")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "prediction_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/prediction_comparison.png")

    return {
        "gnw_rmse": rmse(y_test, pred_gnw),
        "gbdt_rmse": rmse(y_test, pred_gbdt),
        "value_only_rmse": rmse(y_test, pred_value_only),
        "corr_gnw_gbdt": corr_gnw_gbdt,
        "eff_neighbors_mean": float(eff_neighbors.mean()),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 6 — Value Head Comparison (KRR vs MLP)
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_value_head_comparison():
    """Compare KRR and MLP value heads with varying regularisation."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 6: Value Head Comparison (KRR vs MLP)")
    print("=" * 70)

    X, y = make_friedman1(n_samples=2000, n_features=10, noise=0.2, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    base_params = dict(
        n_estimators=200, max_depth=5, num_leaves=31,
        min_child_samples=10, reg_lambda=0.1,
        random_state=42, verbosity=-1,
    )
    rows = []

    # KRR with varying alpha
    for alpha in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        gnw = GNWHybridRegressor(
            gbdt_params=base_params, value_head="krr", krr_alpha=alpha,
        )
        gnw.fit(X_train, y_train)
        yp = gnw.predict(X_test)
        rows.append(dict(Alpha=alpha, Model="GNW-KRR", RMSE=rmse(y_test, yp)))

    # MLP with varying weight decay
    for wd in [1e-5, 1e-4, 1e-3, 1e-2, 0.1]:
        gnw = GNWHybridRegressor(
            gbdt_params=base_params, value_head="mlp",
            mlp_params=dict(
                hidden_dims=(64, 32), activation="relu",
                learning_rate=1e-3, epochs=200, batch_size=128,
                weight_decay=wd, patience=20,
            ),
        )
        gnw.fit(X_train, y_train)
        yp = gnw.predict(X_test)
        rows.append(dict(Alpha=wd, Model="GNW-MLP", RMSE=rmse(y_test, yp)))

    df = pd.DataFrame(rows)

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for model in ["GNW-KRR", "GNW-MLP"]:
        subset = df[df.Model == model]
        ax.semilogx(subset.Alpha, subset.RMSE, marker="o", label=model)
    ax.set_xlabel("Regularisation (α for KRR, weight_decay for MLP)")
    ax.set_ylabel("RMSE")
    ax.set_title("Value Head Comparison — Regularisation Sensitivity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "value_head_comparison.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved: figures/value_head_comparison.png")

    print("\n  KRR α sweep:")
    print(df[df.Model == "GNW-KRR"].to_string(index=False))
    print("\n  MLP weight decay sweep:")
    print(df[df.Model == "GNW-MLP"].to_string(index=False))

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Experiment 7 — Region Bias Diagnostic
# ═══════════════════════════════════════════════════════════════════════════════

def experiment_region_diagnostic():
    """Compute per-leaf target statistics to inform value head choice."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 7: Region Bias Diagnostic")
    print("=" * 70)

    X, y = make_friedman1(n_samples=2000, n_features=10, noise=0.1, random_state=42)

    geometry = TreeKernelGeometry(
        dict(n_estimators=200, max_depth=5, num_leaves=31,
             min_child_samples=10, reg_lambda=0.1,
             random_state=42, verbosity=-1)
    )
    geometry.fit(X, y)

    diag = region_bias_diagnostic(geometry, y)
    print(f"\n  Per-leaf target statistics:")
    for k, v in diag.items():
        print(f"    {k}: {v}")

    return diag


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("GNW OPERATOR — Experimental Validation Suite")
    print("=" * 70)

    results = {}

    results["synthetic"] = experiment_synthetic()
    results["housing"] = experiment_housing()
    results["depth_ablation"] = experiment_depth_ablation()
    results["kernel_analysis"] = experiment_kernel_analysis()
    results["prediction_breakdown"] = experiment_prediction_breakdown()
    results["value_head_comparison"] = experiment_value_head_comparison()
    results["region_diagnostic"] = experiment_region_diagnostic()

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 70)
    print(f"\nFigures saved to: {FIGURES_DIR}/")
    print(f"Results directory: {RESULTS_DIR}/")
    print(f"\nExpected figures:")
    for f in [
        "ablation_depth.png",
        "tree_kernel_analysis.png",
        "prediction_comparison.png",
        "value_head_comparison.png",
    ]:
        path = os.path.join(FIGURES_DIR, f)
        exists = os.path.exists(path)
        print(f"  {'✓' if exists else ' '} {f}")


if __name__ == "__main__":
    main()
