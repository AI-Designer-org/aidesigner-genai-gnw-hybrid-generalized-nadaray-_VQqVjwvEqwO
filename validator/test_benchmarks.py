#!/usr/bin/env python3
"""Layer 2 — Domain-Specific Benchmarks for GNW-Hybrid (Tabular ML).

Provides synthetic benchmark datasets and evaluation harnesses that
test the core hypotheses:

  1. Copying / similarity retrieval — does the tree kernel retrieve
     relevant training samples for test queries?
  2. Piecewise constant approximation — does the model handle
     tree-friendly functions?
  3. Smooth function approximation — does the model handle
     functions requiring interpolation?
  4. Multiplicative interactions — does the model capture
     feature interactions?
  5. High-noise regime — does the model degrade gracefully?
  6. Large-sample efficiency — does the model scale?

Domain: Tabular ML / Tree-Neural Hybrids

Usage:
  python test_benchmarks.py
  python test_benchmarks.py --quick        (smaller benchmark runs)
"""

from __future__ import annotations

import argparse
import math
import sys
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from gnw_hybrid.model import GNWHybridRegressor
from gnw_hybrid.config import GNWModelConfig
from gnw_hybrid.geometry import TreeKernelGeometry
from gnw_hybrid.baselines import (
    train_gbdt_baseline,
    train_krr_baseline,
    train_mlp_baseline,
    train_direct_v_baseline,
)
from gnw_hybrid.utils import (
    regression_metrics,
    train_val_test_split,
    make_smooth_regression,
    make_step_regression,
    make_interaction_regression,
    make_mixed_regression,
    ResultsTracker,
)


# ======================================================================
# Benchmark 1: Smooth Function Regression
# ======================================================================

def benchmark_smooth_regression(
    n_samples: int = 2000,
    n_features: int = 20,
    noise: float = 0.1,
    n_trials: int = 3,
    quick: bool = False,
) -> Dict[str, float]:
    """Benchmark on smooth linear regression.

    Target: y = X[:5] @ w + noise
    Expected: KRR value head should perform well (smooth functions).
    """
    if quick:
        n_samples = 500
        n_trials = 1

    models = {
        "GNW-KRR": lambda: GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        ),
        "GNW-MLP": lambda: GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="mlp",
                mlp_hidden_dims=[64, 32],
                mlp_epochs=50, mlp_batch_size=128,
            ),
            value_head_type="mlp",
            random_state=42,
        ),
        "Raw-GBDT": lambda: train_gbdt_baseline,  # handled separately
        "KRR-Raw": lambda: train_krr_baseline,  # handled separately
        "MLP-Raw": lambda: train_mlp_baseline,  # handled separately
    }

    results: Dict[str, List[float]] = {name: [] for name in models}
    timings: Dict[str, List[float]] = {name: [] for name in models}

    for trial in range(n_trials):
        rng = np.random.RandomState(42 + trial)
        X, y = make_smooth_regression(
            n_samples=n_samples, n_features=n_features,
            noise=noise, random_state=42 + trial,
        )
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, random_state=42 + trial
        )

        for name in models:
            t0 = time.time()
            if name == "Raw-GBDT":
                pred_fn = train_gbdt_baseline(X_train, y_train, X_val=X_val, y_val=y_val)
                pred = pred_fn(X_test)
            elif name == "KRR-Raw":
                pred_fn = train_krr_baseline(
                    X_train, y_train, alpha=1.0, kernel="rbf",
                )
                pred = pred_fn(X_test)
            elif name == "MLP-Raw":
                pred_fn = train_mlp_baseline(
                    X_train, y_train,
                    hidden_dims=[64, 32], epochs=50, batch_size=128,
                )
                pred = pred_fn(X_test)
            else:
                model = models[name]()
                model.fit(X_train, y_train, X_val, y_val)
                pred = model.predict(X_test)

            elapsed = time.time() - t0
            timings[name].append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results[name].append(rmse)

    summary = {}
    for name in results:
        rmses = results[name]
        summary[f"{name}_RMSE_mean"] = float(np.mean(rmses))
        summary[f"{name}_RMSE_std"] = float(np.std(rmses))
        summary[f"{name}_time_mean"] = float(np.mean(timings[name]))

    return summary


# ======================================================================
# Benchmark 2: Step Function (Tree-Friendly)
# ======================================================================

def benchmark_step_regression(
    n_samples: int = 2000,
    n_features: int = 20,
    noise: float = 0.1,
    n_trials: int = 3,
    quick: bool = False,
) -> Dict[str, float]:
    """Benchmark on piecewise constant (step) regression.

    Target: y = I(x1 > 0) + I(x2 > 0.5) + noise
    Expected: Raw GBDT should be near-optimal (trees are piecewise constant).
    GNW-MLP should approach GBDT. This is a stress test for the two-phase
    approach: if GNW loses badly, the tree kernel + refit is not capturing
    the tree-friendly structure.
    """
    if quick:
        n_samples = 500
        n_trials = 1

    models = [
        ("GNW-KRR", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr", random_state=42,
        )),
        ("GNW-MLP", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="mlp",
                mlp_hidden_dims=[64, 32],
                mlp_epochs=50, mlp_batch_size=128,
            ),
            value_head_type="mlp", random_state=42,
        )),
    ]

    results: Dict[str, List[float]] = {}
    timings: Dict[str, List[float]] = {}

    for trial in range(n_trials):
        X, y = make_step_regression(
            n_samples=n_samples, n_features=n_features,
            noise=noise, random_state=42 + trial,
        )
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, random_state=42 + trial
        )

        for name, model in models:
            t0 = time.time()
            model.fit(X_train, y_train, X_val, y_val)
            pred = model.predict(X_test)
            elapsed = time.time() - t0
            timings.setdefault(name, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(name, []).append(rmse)

        # Baselines
        for bname, bfn, bkwargs in [
            ("Raw-GBDT", train_gbdt_baseline,
             {"X_val": X_val, "y_val": y_val}),
            ("KRR-Raw", train_krr_baseline, {"alpha": 1.0, "kernel": "rbf"}),
            ("MLP-Raw", train_mlp_baseline,
             {"hidden_dims": [64, 32], "epochs": 50, "batch_size": 128}),
        ]:
            t0 = time.time()
            pred_fn = bfn(X_train, y_train, **bkwargs)
            pred = pred_fn(X_test)
            elapsed = time.time() - t0
            timings.setdefault(bname, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(bname, []).append(rmse)

    summary = {}
    for name in results:
        rmses = results[name]
        summary[f"{name}_RMSE_mean"] = float(np.mean(rmses))
        summary[f"{name}_RMSE_std"] = float(np.std(rmses))
        summary[f"{name}_time_mean"] = float(np.mean(timings[name]))

    return summary


# ======================================================================
# Benchmark 3: Multiplicative Interactions
# ======================================================================

def benchmark_interaction_regression(
    n_samples: int = 2000,
    n_features: int = 20,
    noise: float = 0.1,
    n_trials: int = 3,
    quick: bool = False,
) -> Dict[str, float]:
    """Benchmark on multiplicative interactions.

    Target: y = x1*x2 + sin(x3) + exp(-x4^2) + noise
    Tests ability to capture multiplicative interactions that GBDT
    may struggle with (trees use axis-aligned splits).

    Expected: GNW-MLP may outperform raw GBDT on this task.
    """
    if quick:
        n_samples = 500
        n_trials = 1

    models = [
        ("GNW-KRR", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr", random_state=42,
        )),
        ("GNW-MLP", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="mlp",
                mlp_hidden_dims=[64, 32],
                mlp_epochs=50, mlp_batch_size=128,
            ),
            value_head_type="mlp", random_state=42,
        )),
    ]

    results: Dict[str, List[float]] = {}
    timings: Dict[str, List[float]] = {}

    for trial in range(n_trials):
        X, y = make_interaction_regression(
            n_samples=n_samples, n_features=n_features,
            noise=noise, random_state=42 + trial,
        )
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, random_state=42 + trial
        )

        for name, model in models:
            t0 = time.time()
            model.fit(X_train, y_train, X_val, y_val)
            pred = model.predict(X_test)
            elapsed = time.time() - t0
            timings.setdefault(name, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(name, []).append(rmse)

        for bname, bfn, bkwargs in [
            ("Raw-GBDT", train_gbdt_baseline,
             {"X_val": X_val, "y_val": y_val}),
            ("KRR-Raw", train_krr_baseline, {"alpha": 1.0, "kernel": "rbf"}),
            ("MLP-Raw", train_mlp_baseline,
             {"hidden_dims": [64, 32], "epochs": 50, "batch_size": 128}),
        ]:
            t0 = time.time()
            pred_fn = bfn(X_train, y_train, **bkwargs)
            pred = pred_fn(X_test)
            elapsed = time.time() - t0
            timings.setdefault(bname, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(bname, []).append(rmse)

    summary = {}
    for name in results:
        rmses = results[name]
        summary[f"{name}_RMSE_mean"] = float(np.mean(rmses))
        summary[f"{name}_RMSE_std"] = float(np.std(rmses))
        summary[f"{name}_time_mean"] = float(np.mean(timings[name]))

    return summary


# ======================================================================
# Benchmark 4: Mixed Functions (Smooth + Step)
# ======================================================================

def benchmark_mixed_regression(
    n_samples: int = 2000,
    n_features: int = 20,
    noise: float = 0.1,
    n_trials: int = 3,
    quick: bool = False,
) -> Dict[str, float]:
    """Benchmark on mixed smooth + step function.

    Target: y = sin(x1) + I(x2 > 0) + x3^2 + noise
    Tests ability to handle both continuous and discrete structure.

    Expected: GNW should match or beat single-paradigm baselines.
    """
    if quick:
        n_samples = 500
        n_trials = 1

    models = [
        ("GNW-KRR", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr", random_state=42,
        )),
        ("GNW-MLP", GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="mlp",
                mlp_hidden_dims=[64, 32],
                mlp_epochs=50, mlp_batch_size=128,
            ),
            value_head_type="mlp", random_state=42,
        )),
    ]

    results: Dict[str, List[float]] = {}
    timings: Dict[str, List[float]] = {}

    for trial in range(n_trials):
        X, y = make_mixed_regression(
            n_samples=n_samples, n_features=n_features,
            noise=noise, random_state=42 + trial,
        )
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, random_state=42 + trial
        )

        for name, model in models:
            t0 = time.time()
            model.fit(X_train, y_train, X_val, y_val)
            pred = model.predict(X_test)
            elapsed = time.time() - t0
            timings.setdefault(name, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(name, []).append(rmse)

        for bname, bfn, bkwargs in [
            ("Raw-GBDT", train_gbdt_baseline,
             {"X_val": X_val, "y_val": y_val}),
            ("KRR-Raw", train_krr_baseline, {"alpha": 1.0, "kernel": "rbf"}),
            ("MLP-Raw", train_mlp_baseline,
             {"hidden_dims": [64, 32], "epochs": 50, "batch_size": 128}),
        ]:
            t0 = time.time()
            pred_fn = bfn(X_train, y_train, **bkwargs)
            pred = pred_fn(X_test)
            elapsed = time.time() - t0
            timings.setdefault(bname, []).append(elapsed)
            rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
            results.setdefault(bname, []).append(rmse)

    summary = {}
    for name in results:
        rmses = results[name]
        summary[f"{name}_RMSE_mean"] = float(np.mean(rmses))
        summary[f"{name}_RMSE_std"] = float(np.std(rmses))
        summary[f"{name}_time_mean"] = float(np.mean(timings[name]))

    return summary


# ======================================================================
# Benchmark 5: Attention Concentration Probe
# ======================================================================

def benchmark_attention_concentration(
    n_samples: int = 1000,
    n_features: int = 10,
    n_trials: int = 3,
    quick: bool = False,
) -> Dict[str, float]:
    """Probe whether attention weights are meaningfully concentrated.

    For a well-functioning tree kernel, queries should attend to a
    moderate fraction of training samples (not all, not just one).

    Metrics:
    - mean_nonzero_weights: average number of non-zero attention weights
    - pct_dense: percentage of kernel matrix that is non-zero
    - attention_entropy: entropy of normalized attention weights
    """
    if quick:
        n_samples = 500
        n_trials = 1

    all_stats: Dict[str, List[float]] = {
        "mean_nonzero": [], "pct_dense": [], "attention_entropy": [],
    }

    for trial in range(n_trials):
        rng = np.random.RandomState(42 + trial)
        X = rng.randn(n_samples, n_features)
        y = X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + 0.1 * rng.randn(n_samples)
        y = y / np.std(y)

        X_tr, X_te = X[:int(n_samples * 0.7)], X[int(n_samples * 0.7):]
        y_tr = y[:int(n_samples * 0.7)]

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=100, gbdt_num_leaves=31,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X_tr, y_tr)

        # Compute attention matrix
        test_leaves = model.geometry_.predict_leaves(X_te)
        K_test = model.geometry_.compute_tree_kernel(test_leaves, model.train_leaves_)

        # Row-normalize to get attention weights
        row_sums = K_test.sum(axis=1)
        row_sums[row_sums == 0] = 1.0
        attn_weights = K_test / row_sums[:, np.newaxis]

        # Statistics
        nonzero_per_row = np.count_nonzero(K_test, axis=1)
        pct_dense = np.mean(K_test > 0) * 100

        # Attention entropy (normalized to [0, 1])
        n_train = attn_weights.shape[1]
        entropy_per_row = -np.sum(
            attn_weights * np.log(attn_weights + 1e-15), axis=1
        ) / np.log(n_train)
        mean_entropy = float(np.mean(entropy_per_row))

        all_stats["mean_nonzero"].append(float(np.mean(nonzero_per_row)))
        all_stats["pct_dense"].append(pct_dense)
        all_stats["attention_entropy"].append(mean_entropy)

    return {
        "mean_nonzero_weights_mean": float(np.mean(all_stats["mean_nonzero"])),
        "pct_dense_mean": float(np.mean(all_stats["pct_dense"])),
        "attention_entropy_mean": float(np.mean(all_stats["attention_entropy"])),
    }


# ======================================================================
# Benchmark 6: Large-Sample Scaling
# ======================================================================

def benchmark_large_sample_scaling(
    n_samples: int = 10000,
    n_features: int = 20,
    quick: bool = False,
) -> Dict[str, float]:
    """Benchmark on a larger dataset to test scaling behavior.

    Checks whether training time and memory remain manageable.
    """
    if quick:
        n_samples = 2000

    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, n_features)
    y = X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + 0.2 * rng.randn(n_samples)
    y = y / np.std(y)

    # KRR value head (requires full kernel matrix — O(N^3) solve)
    t0 = time.time()
    model_krr = GNWHybridRegressor(
        config=GNWModelConfig(
            gbdt_n_estimators=50, gbdt_num_leaves=16,
            value_head="krr", krr_alpha=1.0,
        ),
        value_head_type="krr",
        random_state=42,
    )
    model_krr.fit(X[:n_samples//2], y[:n_samples//2])
    time_krr = time.time() - t0
    pred_krr = model_krr.predict(X[n_samples//2:])
    rmse_krr = float(np.sqrt(np.mean((pred_krr - y[n_samples//2:]) ** 2)))
    n_train_krr = int(n_samples // 2)

    # MLP value head (mini-batch training, no kernel matrix)
    t0 = time.time()
    model_mlp = GNWHybridRegressor(
        config=GNWModelConfig(
            gbdt_n_estimators=50, gbdt_num_leaves=16,
            value_head="mlp",
            mlp_hidden_dims=[64, 32],
            mlp_epochs=20, mlp_batch_size=256,
        ),
        value_head_type="mlp",
        random_state=42,
    )
    model_mlp.fit(X[:n_samples//2], y[:n_samples//2])
    time_mlp = time.time() - t0
    pred_mlp = model_mlp.predict(X[n_samples//2:])
    rmse_mlp = float(np.sqrt(np.mean((pred_mlp - y[n_samples//2:]) ** 2)))

    return {
        "n_train": int(n_samples // 2),
        "n_test": int(n_samples // 2),
        "KRR_fit_time": time_krr,
        "KRR_RMSE": rmse_krr,
        "MLP_fit_time": time_mlp,
        "MLP_RMSE": rmse_mlp,
    }


# ======================================================================
# Benchmark Runner
# ======================================================================

def run_all_benchmarks(quick: bool = False) -> Dict[str, Dict[str, float]]:
    """Run all domain-specific benchmarks and return summaries."""
    results = {}

    print("=" * 72)
    print("GNW-Hybrid Domain-Specific Benchmarks")
    print("=" * 72)
    print()

    # Benchmark 1: Smooth
    print("[1/6] Smooth Regression Benchmark...")
    results["smooth"] = benchmark_smooth_regression(quick=quick)
    print(f"  GNW-KRR  RMSE: {results['smooth'].get('GNW-KRR_RMSE_mean', 0):.4f}")
    print(f"  GNW-MLP  RMSE: {results['smooth'].get('GNW-MLP_RMSE_mean', 0):.4f}")
    print(f"  Raw-GBDT RMSE: {results['smooth'].get('Raw-GBDT_RMSE_mean', 0):.4f}")
    print()

    # Benchmark 2: Step
    print("[2/6] Step Regression Benchmark (tree-friendly)...")
    results["step"] = benchmark_step_regression(quick=quick)
    print(f"  GNW-KRR  RMSE: {results['step'].get('GNW-KRR_RMSE_mean', 0):.4f}")
    print(f"  GNW-MLP  RMSE: {results['step'].get('GNW-MLP_RMSE_mean', 0):.4f}")
    print(f"  Raw-GBDT RMSE: {results['step'].get('Raw-GBDT_RMSE_mean', 0):.4f}")
    print()

    # Benchmark 3: Interactions
    print("[3/6] Interaction Regression Benchmark...")
    results["interaction"] = benchmark_interaction_regression(quick=quick)
    print(f"  GNW-KRR  RMSE: {results['interaction'].get('GNW-KRR_RMSE_mean', 0):.4f}")
    print(f"  GNW-MLP  RMSE: {results['interaction'].get('GNW-MLP_RMSE_mean', 0):.4f}")
    print(f"  Raw-GBDT RMSE: {results['interaction'].get('Raw-GBDT_RMSE_mean', 0):.4f}")
    print()

    # Benchmark 4: Mixed
    print("[4/6] Mixed Regression Benchmark...")
    results["mixed"] = benchmark_mixed_regression(quick=quick)
    print(f"  GNW-KRR  RMSE: {results['mixed'].get('GNW-KRR_RMSE_mean', 0):.4f}")
    print(f"  GNW-MLP  RMSE: {results['mixed'].get('GNW-MLP_RMSE_mean', 0):.4f}")
    print(f"  Raw-GBDT RMSE: {results['mixed'].get('Raw-GBDT_RMSE_mean', 0):.4f}")
    print()

    # Benchmark 5: Attention concentration
    print("[5/6] Attention Concentration Probe...")
    results["attention"] = benchmark_attention_concentration(quick=quick)
    print(f"  Mean non-zero weights: {results['attention'].get('mean_nonzero_weights_mean', 0):.1f}")
    print(f"  Kernel density: {results['attention'].get('pct_dense_mean', 0):.2f}%")
    print(f"  Attention entropy: {results['attention'].get('attention_entropy_mean', 0):.3f}")
    print()

    # Benchmark 6: Large-scale
    print("[6/6] Large-Sample Scaling Benchmark...")
    results["large_scale"] = benchmark_large_sample_scaling(quick=quick)
    print(f"  Training samples: {results['large_scale'].get('n_train', 0)}")
    print(f"  KRR  fit time: {results['large_scale'].get('KRR_fit_time', 0):.1f}s, RMSE: {results['large_scale'].get('KRR_RMSE', 0):.4f}")
    print(f"  MLP  fit time: {results['large_scale'].get('MLP_fit_time', 0):.1f}s, RMSE: {results['large_scale'].get('MLP_RMSE', 0):.4f}")
    print()

    print("=" * 72)
    print("Benchmarks complete.")
    print("=" * 72)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GNW-Hybrid Domain Benchmarks")
    parser.add_argument("--quick", action="store_true", help="Run smaller benchmarks")
    args = parser.parse_args()

    results = run_all_benchmarks(quick=args.quick)

    # Print summary table
    print("\nSummary Table:")
    print(f"{'Dataset':<20} {'GNW-KRR':<12} {'GNW-MLP':<12} {'Raw-GBDT':<12}")
    print("-" * 56)
    for dataset in ["smooth", "step", "interaction", "mixed"]:
        if dataset in results:
            krr = results[dataset].get("GNW-KRR_RMSE_mean", float("nan"))
            mlp = results[dataset].get("GNW-MLP_RMSE_mean", float("nan"))
            gbdt = results[dataset].get("Raw-GBDT_RMSE_mean", float("nan"))
            print(f"{dataset:<20} {krr:<12.4f} {mlp:<12.4f} {gbdt:<12.4f}")
