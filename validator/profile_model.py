#!/usr/bin/env python3
"""Layer 4 — Profiling the GNW-Hybrid model with torch.profiler.

Measures:
  - Phase 1: GBDT training + leaf extraction time/memory
  - Phase 2a: KRR value head (kernel matrix + solve)
  - Phase 2b: MLP value head (mini-batch training)
  - Phase 3: Attention aggregation at inference
  - FLOP estimate (via parameter count × operations)
  - Memory usage (peak and per-operation)

Usage:
  python profile_model.py
  python profile_model.py --mode train
  python profile_model.py --value-head mlp
  python profile_model.py --quick     (smaller data)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from gnw_hybrid.model import GNWHybridRegressor
from gnw_hybrid.config import GNWModelConfig
from gnw_hybrid.geometry import TreeKernelGeometry
from gnw_hybrid.value_heads import KRRValueHead, MLPValueHead
from gnw_hybrid.utils import count_params


def build_synthetic_data(
    n_train: int = 2000,
    n_test: int = 500,
    n_features: int = 20,
    seed: int = 42,
) -> tuple:
    """Build synthetic tabular regression data.

    Returns
    -------
    X_train : ndarray (n_train, n_features)
    y_train : ndarray (n_train,)
    X_test  : ndarray (n_test, n_features)
    y_test  : ndarray (n_test,)
    """
    rng = np.random.RandomState(seed)
    X_train = rng.randn(n_train, n_features)
    y_train = (
        X_train[:, 0] * X_train[:, 1]
        + np.sin(X_train[:, 2])
        + 0.2 * rng.randn(n_train)
    )
    X_test = rng.randn(n_test, n_features)
    y_test = (
        X_test[:, 0] * X_test[:, 1]
        + np.sin(X_test[:, 2])
        + 0.2 * rng.randn(n_test)
    )
    return X_train, y_train, X_test, y_test


def profile_phase1_geometry(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
) -> Dict[str, Any]:
    """Profile Phase 1: GBDT training and leaf extraction."""
    print("\n--- Phase 1: GBDT Geometry (Q/K) ---")

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "n_estimators": n_estimators,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "verbosity": -1,
        },
    )

    t0 = time.time()
    geo.fit(X_train, y_train)
    fit_time = time.time() - t0

    leaves = geo.train_leaves_
    n_trees = leaves.shape[1]

    # Leaf extraction timing
    t0 = time.time()
    for _ in range(10):
        _ = geo.predict_leaves(X_train[:100])
    leaf_extract_time = (time.time() - t0) / 10

    # One-hot encoding timing
    t0 = time.time()
    for _ in range(10):
        _ = geo.leaves_to_onehot(leaves[:100])
    onehot_time = (time.time() - t0) / 10

    # Kernel computation timing (small slice)
    t0 = time.time()
    for _ in range(5):
        _ = geo.compute_tree_kernel(leaves[:50], leaves[:50])
    kernel_time = (time.time() - t0) / 5

    # Memory estimate
    total_leaves = int(leaves.max() + 1) if len(leaves) > 0 else 0
    onehot_dense_mb = (leaves.shape[0] * total_leaves * 4) / (1024 ** 2)
    onehot_sparse_mb = (leaves.shape[0] * n_trees * 4) / (1024 ** 2)

    print(f"  Train samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
    print(f"  Trees: {n_trees}, Total leaves: {total_leaves}")
    print(f"  GBDT fit time: {fit_time:.3f}s")
    print(f"  Leaf extraction (100 samples): {leaf_extract_time*1000:.2f}ms")
    print(f"  One-hot encoding (100 samples): {onehot_time*1000:.2f}ms")
    print(f"  Kernel (50×50): {kernel_time*1000:.2f}ms")
    print(f"  One-hot dense estimate: {onehot_dense_mb:.1f} MB")
    print(f"  One-hot sparse estimate: {onehot_sparse_mb:.1f} MB")

    return {
        "phase": "geometry",
        "gbdt_fit_time": fit_time,
        "n_trees": n_trees,
        "total_leaves": total_leaves,
        "leaf_extract_time_ms": leaf_extract_time * 1000,
        "onehot_time_ms": onehot_time * 1000,
        "kernel_time_ms": kernel_time * 1000,
        "onehot_dense_mb": onehot_dense_mb,
        "onehot_sparse_mb": onehot_sparse_mb,
    }


def profile_phase2a_krr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """Profile Phase 2a: KRR value head."""
    print("\n--- Phase 2a: KRR Value Head ---")

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={
            "n_estimators": 100,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
    )
    geo.fit(X_train, y_train)

    # Kernel matrix computation
    t0 = time.time()
    K_train = geo.compute_tree_kernel(geo.train_leaves_, geo.train_leaves_)
    kernel_build_time = time.time() - t0

    # KRR fit
    head = KRRValueHead(alpha=alpha)
    t0 = time.time()
    head.fit(X_train, y_train, kernel_matrix=K_train)
    krr_fit_time = time.time() - t0

    # KRR predict with kernel (attention aggregation)
    t0 = time.time()
    pred = head.predict_with_kernel(K_train)
    krr_pred_time = time.time() - t0

    n = K_train.shape[0]
    kernel_memory_mb = (n * n * 8) / (1024 ** 2)  # float64

    print(f"  N={n}, Kernel matrix: {K_train.shape}")
    print(f"  Kernel build: {kernel_build_time:.3f}s")
    print(f"  KRR fit (solve): {krr_fit_time:.3f}s")
    print(f"  KRR predict (N×N): {krr_pred_time*1000:.1f}ms")
    print(f"  Kernel memory: {kernel_memory_mb:.1f} MB (float64)")
    print(f"  Condition number (K+αI): {np.linalg.cond(K_train + alpha * np.eye(n)):.1f}")

    return {
        "phase": "krr_value_head",
        "kernel_build_time": kernel_build_time,
        "krr_fit_time": krr_fit_time,
        "krr_pred_time_ms": krr_pred_time * 1000,
        "kernel_memory_mb": kernel_memory_mb,
        "cond_number": float(np.linalg.cond(K_train + alpha * np.eye(n))),
    }


def profile_phase2b_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_dims: Optional[list] = None,
    epochs: int = 50,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Profile Phase 2b: MLP value head."""
    print("\n--- Phase 2b: MLP Value Head ---")

    if hidden_dims is None:
        hidden_dims = [64, 32]

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={
            "n_estimators": 100,
            "num_leaves": 31,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
    )
    geo.fit(X_train, y_train)
    onehot = geo.leaves_to_onehot(geo.train_leaves_)

    head = MLPValueHead(
        input_dim=onehot.shape[1],
        hidden_dims=hidden_dims,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.1,
        verbose=True,
    )

    t0 = time.time()
    head.fit(onehot, y_train)
    mlp_fit_time = time.time() - t0

    # Predict timing
    t0 = time.time()
    for _ in range(10):
        _ = head.predict(onehot[:100])
    mlp_pred_time = (time.time() - t0) / 10

    count_params(head)
    n_params = sum(p.numel() for p in head.net.parameters())

    print(f"  Input dimension: {onehot.shape[1]}")
    print(f"  Hidden layers: {hidden_dims}")
    print(f"  Epochs: {epochs}, Batch size: {batch_size}")
    print(f"  MLP fit time: {mlp_fit_time:.3f}s")
    print(f"  MLP predict (100 samples): {mlp_pred_time*1000:.2f}ms")
    print(f"  Total parameters: {n_params:,}")

    return {
        "phase": "mlp_value_head",
        "input_dim": onehot.shape[1],
        "mlp_fit_time": mlp_fit_time,
        "mlp_pred_time_ms": mlp_pred_time * 1000,
        "n_params": n_params,
    }


def profile_phase3_attention(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> Dict[str, Any]:
    """Profile Phase 3: Attention aggregation."""
    print("\n--- Phase 3: Attention Aggregation ---")

    model = GNWHybridRegressor(
        config=GNWModelConfig(
            gbdt_n_estimators=100,
            gbdt_num_leaves=31,
            value_head="krr",
            krr_alpha=1.0,
        ),
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # Efficient attention
    t0 = time.time()
    for _ in range(10):
        pred_eff = model.predict(X_test)
    eff_time = (time.time() - t0) / 10

    # Naive attention (dense kernel)
    model.attention_mode = "naive"
    t0 = time.time()
    for _ in range(10):
        pred_naive = model.predict(X_test)
    naive_time = (time.time() - t0) / 10

    # Verify equivalence
    assert np.allclose(pred_eff, pred_naive, atol=1e-10), (
        "Efficient and naive attention differ"
    )
    model.attention_mode = "efficient"

    # Attention stats
    stats = model.get_attention_stats(X_test)

    n_test = X_test.shape[0]
    n_train = X_train.shape[0]

    print(f"  Test samples: {n_test}, Train samples: {n_train}")
    print(f"  Efficient predict: {eff_time*1000:.2f}ms")
    print(f"  Naive predict:     {naive_time*1000:.2f}ms")
    print(f"  Speedup: {naive_time/eff_time:.1f}×")
    print(f"  Non-zero weights/query: {stats['mean_nonzero_weights']:.1f}")
    print(f"  Kernel density: {stats['pct_dense']:.2f}%")

    return {
        "phase": "attention",
        "efficient_predict_ms": eff_time * 1000,
        "naive_predict_ms": naive_time * 1000,
        "speedup": naive_time / eff_time,
        "mean_nonzero_weights": stats["mean_nonzero_weights"],
        "pct_dense": stats["pct_dense"],
    }


def profile_full_pipeline(value_head: str = "krr", n_train: int = 2000) -> Dict[str, Any]:
    """Time the full 3-phase pipeline end-to-end."""
    print(f"\n{'=' * 60}")
    print(f"Full Pipeline Profile (value_head={value_head}, N={n_train})")
    print(f"{'=' * 60}")

    rng = np.random.RandomState(42)
    X = rng.randn(n_train + 500, 20)
    y = X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + 0.2 * rng.randn(n_train + 500)
    y = y / np.std(y)
    X_tr, X_te = X[:n_train], X[n_train:]
    y_tr, y_te = y[:n_train], y[n_train:]

    cfg = GNWModelConfig(
        gbdt_n_estimators=100,
        gbdt_num_leaves=31,
        gbdt_learning_rate=0.1,
        value_head=value_head,
        krr_alpha=1.0,
        mlp_hidden_dims=[64, 32],
        mlp_epochs=50,
        mlp_batch_size=256,
    )

    t0 = time.time()
    model = GNWHybridRegressor(
        config=cfg,
        value_head_type=value_head,
        attention_mode="efficient",
        random_state=42,
    )
    model.fit(X_tr, y_tr, X_te, y_te)
    total_fit_time = time.time() - t0

    # Predict timing
    n_warmup = 5
    for _ in range(n_warmup):
        _ = model.predict(X_te)

    t0 = time.time()
    n_rep = 20
    for _ in range(n_rep):
        pred = model.predict(X_te)
    avg_pred_time = (time.time() - t0) / n_rep

    rmse = float(np.sqrt(np.mean((pred - y_te) ** 2)))

    print(f"  Total fit time: {total_fit_time:.3f}s")
    print(f"  Avg predict time ({X_te.shape[0]} samples): {avg_pred_time*1000:.2f}ms")
    print(f"  Throughput: {X_te.shape[0] / avg_pred_time:.0f} samples/s")
    print(f"  Test RMSE: {rmse:.4f}")

    return {
        "value_head": value_head,
        "n_train": n_train,
        "total_fit_time": total_fit_time,
        "avg_predict_ms": avg_pred_time * 1000,
        "throughput_samples_per_sec": X_te.shape[0] / avg_pred_time,
        "test_rmse": rmse,
    }


def flops_estimate(n_train: int = 2000, n_features: int = 20,
                   n_trees: int = 100, n_leaves: int = 31,
                   mlp_params: int = 50000) -> None:
    """Estimate FLOPs for each phase of the GNW-Hybrid pipeline."""
    print("\n--- FLOP Estimate ---")

    # Phase 1: GBDT
    # Each tree: O(N * features * depth * num_leaves)
    depth = int(np.ceil(np.log2(n_leaves)))
    gbdt_flops_per_tree = n_train * n_features * depth * n_leaves
    gbdt_flops = gbdt_flops_per_tree * n_trees

    # Phase 2a: KRR
    # Kernel matrix: O(N^2 * T) for pairwise leaf comparison
    # KRR solve: O(N^3)
    kernel_flops = n_train * n_train * n_trees
    krr_solve_flops = n_train ** 3

    # Phase 2b: MLP
    # Forward: sum(hidden_dims[i] * hidden_dims[i+1]) per sample per epoch
    mlp_forward_flops_per_epoch = n_train * n_leaves * n_trees * 64 + n_train * 64 * 32
    mlp_backward_flops_per_epoch = mlp_forward_flops_per_epoch * 2  # approx 2× forward
    mlp_flops = (mlp_forward_flops_per_epoch + mlp_backward_flops_per_epoch) * 50  # 50 epochs

    # Phase 3: Attention aggregation
    # Efficient: O(n_test * T * avg_leaf_size)
    avg_leaf_size = n_train / n_leaves
    attn_flops_per_sample = n_trees * avg_leaf_size
    attn_flops = attn_flops_per_sample * n_train  # for all test = train (eval)

    print(f"  {'Component':<30s} {'Est. FLOPs':<15s} {'Notes'}")
    print(f"  {'-'*30} {'-'*15} {'-'*30}")
    print(f"  {'Phase 1: GBDT training':<30s} {gbdt_flops:<15.2e} {n_trees} trees, depth {depth}")
    print(f"  {'Phase 2a: KRR kernel':<30s} {kernel_flops:<15.2e} {n_train}² × {n_trees}")
    print(f"  {'Phase 2a: KRR solve':<30s} {krr_solve_flops:<15.2e} O(N³)")
    print(f"  {'Phase 2b: MLP train':<30s} {mlp_flops:<15.2e} 50 epochs")
    print(f"  {'Phase 3: Attention':<30s} {attn_flops:<15.2e} efficient")

    total_forward = (gbdt_flops + kernel_flops + krr_solve_flops
                     + mlp_flops + attn_flops)
    print(f"  {'Total (all phases)':<30s} {total_forward:<15.2e}")


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GNW-Hybrid Profiling")
    parser.add_argument("--quick", action="store_true",
                        help="Smaller data for quick profiling")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["all", "forward", "train"],
                        help="Profiling mode (train=all, forward=inference only)")
    parser.add_argument("--value-head", type=str, default="krr",
                        choices=["krr", "mlp"],
                        help="Value head to profile in full pipeline")
    args = parser.parse_args()

    print("=" * 72)
    print("GNW-Hybrid Profiler")
    print("Generalized Nadaraya-Watson Attention via Tree-Routed QKV")
    print("=" * 72)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if args.quick:
        n_train, n_test, n_features = 500, 200, 10
    else:
        n_train, n_test, n_features = 2000, 500, 20

    X_train, y_train, X_test, y_test = build_synthetic_data(
        n_train, n_test, n_features
    )

    results: Dict[str, Any] = {}

    if args.mode in ("all", "train"):
        results["phase1"] = profile_phase1_geometry(
            X_train, y_train,
            n_estimators=50 if args.quick else 100,
        )

        results["phase2a"] = profile_phase2a_krr(X_train, y_train)

        results["phase2b"] = profile_phase2b_mlp(
            X_train, y_train,
            epochs=20 if args.quick else 50,
        )

        results["phase3"] = profile_phase3_attention(
            X_train, y_train, X_test,
        )

        results["pipeline"] = profile_full_pipeline(
            value_head=args.value_head,
            n_train=n_train,
        )

    flops_estimate(
        n_train=n_train,
        n_features=n_features,
        n_trees=100,
        n_leaves=31,
    )

    # Summary
    print("\n" + "=" * 72)
    print("Profile Summary")
    print("=" * 72)
    if "phase1" in results:
        p1 = results["phase1"]
        print(f"  GBDT fit: {p1['gbdt_fit_time']:.2f}s ({p1['n_trees']} trees)")
    if "phase2a" in results:
        p2a = results["phase2a"]
        print(f"  KRR kernel build: {p2a['kernel_build_time']:.2f}s, solve: {p2a['krr_fit_time']:.2f}s")
    if "phase2b" in results:
        p2b = results["phase2b"]
        print(f"  MLP fit: {p2b['mlp_fit_time']:.2f}s ({p2b['n_params']:,} params)")
    if "pipeline" in results:
        pp = results["pipeline"]
        print(f"  Full pipeline: {pp['total_fit_time']:.2f}s, "
              f"throughput: {pp['throughput_samples_per_sec']:.0f} samples/s, "
              f"RMSE: {pp['test_rmse']:.4f}")
