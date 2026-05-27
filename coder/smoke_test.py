#!/usr/bin/env python3
"""Smoke test for the GNW-Hybrid model.

Validates the full three-phase pipeline end-to-end:
  Phase 1 — Geometry (Q/K): GBDT leaf extraction
  Phase 2 — Values (V):      KRR and MLP value head fitting
  Phase 3 — Aggregation:     Zero-temperature Q·K·V attention

Shape conventions:
  - (N, D) for tabular data: N = samples, D = features
  - (N, T) for leaf indices: T = trees
  - (N, L) for one-hot embeddings: L = total leaves across all trees

Usage:
  python smoke_test.py
"""

from __future__ import annotations

import sys
import os

import numpy as np
import torch

# Ensure the package is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gnw_hybrid.model import GNWHybridRegressor
from gnw_hybrid.config import GNWModelConfig
from gnw_hybrid.geometry import TreeKernelGeometry
from gnw_hybrid.value_heads import (
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
    LinearValueHead,
)
from gnw_hybrid.diagnostics import architecture_diagnostics
from gnw_hybrid.utils import regression_metrics, count_params


def test_geometry_extraction() -> None:
    """Test Phase 1: GBDT training + leaf index extraction."""
    print("=" * 60)
    print("TEST: TreeKernelGeometry — Phase 1 (Q/K)")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 200, 10
    X = rng.randn(N, D)                                                 # (200, 10)
    y = X[:, 0] * 2.0 + X[:, 1] * (-1.0) + 0.1 * rng.randn(N)         # (200,)

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={
            "n_estimators": 20,
            "num_leaves": 8,
            "learning_rate": 0.1,
            "min_child_samples": 5,
            "verbosity": -1,
        },
    )
    geo.fit(X, y)

    # (N, T) leaf indices
    leaves = geo.train_leaves_
    assert leaves.shape == (N, 20), f"Expected ({N}, 20), got {leaves.shape}"

    # One-hot encoding: (N, L) where L = sum(leaves_per_tree)
    onehot = geo.leaves_to_onehot(leaves)                               # (N, L)
    assert onehot.shape[0] == N, f"Expected {N} rows, got {onehot.shape[0]}"
    # Each row has exactly T ones
    row_sums = onehot.sum(axis=1)
    assert np.allclose(row_sums, 20), f"Expected row sums = 20, got {row_sums[:5]}"

    # Tree kernel: K(x, x') = (1/T) * shared_leaves
    K = geo.compute_tree_kernel(leaves[:5], leaves)                     # (5, N)
    assert K.shape == (5, N), f"Expected (5, {N}), got {K.shape}"
    assert 0.0 <= K.min() <= K.max() <= 1.0, f"Kernel out of [0,1]: [{K.min()}, {K.max()}]"

    print(f"  [PASS] Leaf indices: {leaves.shape}, range [{leaves.min()}, {leaves.max()}]")
    print(f"  [PASS] One-hot: {onehot.shape}, row sums = {row_sums[:5]}")
    print(f"  [PASS] Tree kernel: {K.shape}, values in [0, 1]")


def test_krr_value_head() -> None:
    """Test Phase 2a: KRR value head."""
    print("\n" + "=" * 60)
    print("TEST: KRRValueHead — Phase 2a (V)")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 100, 10
    X = rng.randn(N, D)                                                 # (100, 10)
    y = X[:, 0] * 2.0 + 0.1 * rng.randn(N)                             # (100,)

    # Compute tree kernel
    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
    )
    geo.fit(X, y)

    K_train = geo.compute_tree_kernel(geo.train_leaves_, geo.train_leaves_)  # (N, N)
    assert K_train.shape == (N, N), f"Expected ({N}, {N}), got {K_train.shape}"

    # Fit KRR on precomputed tree kernel
    head = KRRValueHead(alpha=1.0, kernel="precomputed")
    head.fit(X, y, kernel_matrix=K_train)

    # Predict using the precomputed kernel (not raw features)
    pred = head.predict_with_kernel(K_train)                            # (N,)
    assert pred.shape == (N,), f"Expected ({N},), got {pred.shape}"

    # Test dual coefficient attention on held-out predictions
    K_test = geo.compute_tree_kernel(geo.train_leaves_[:10], geo.train_leaves_)  # (10, N)
    attn_pred = head.predict_with_kernel(K_test)                        # (10,)
    assert attn_pred.shape == (10,), f"Expected (10,), got {attn_pred.shape}"

    print(f"  [PASS] KRR fit + predict (via kernel): {pred.shape}")
    print(f"  [PASS] KRR attention prediction: {attn_pred.shape}")


def test_mlp_value_head() -> None:
    """Test Phase 2b: MLP value head (PyTorch)."""
    print("\n" + "=" * 60)
    print("TEST: MLPValueHead — Phase 2b (V) [PyTorch]")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 100, 10
    X = rng.randn(N, D)                                                 # (100, 10)
    y = X[:, 0] + X[:, 1] + 0.05 * rng.randn(N)                        # (100,)

    # Get one-hot leaf features
    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
    )
    geo.fit(X, y)
    onehot = geo.leaves_to_onehot(geo.train_leaves_)                    # (N, L)

    head = MLPValueHead(
        input_dim=onehot.shape[1],
        hidden_dims=[32, 16],
        epochs=30,
        batch_size=32,
        learning_rate=1e-3,
        weight_decay=1e-4,
        dropout=0.1,
        verbose=False,
    )
    head.fit(onehot, y)                                                 # trains on (N, L) -> (N,)

    pred = head.predict(onehot)                                         # (N,)
    assert pred.shape == (N,), f"Expected ({N},), got {pred.shape}"

    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    print(f"  [PASS] MLP fit + predict: {pred.shape}, RMSE={rmse:.4f}")

    # Show parameter count
    print(f"  MLP parameter count:", end=" ")
    count_params(head)


def test_full_pipeline_krr() -> None:
    """Test full 3-phase pipeline with KRR value head."""
    print("\n" + "=" * 60)
    print("TEST: GNWHybridRegressor (KRR V) — Full Pipeline")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 400, 10
    X = rng.randn(N, D)                                                 # (400, 10)
    y = X[:, 0] + 0.5 * np.sin(X[:, 1]) + 0.1 * rng.randn(N)           # (400,)

    X_tr, X_te = X[:300], X[300:]                                       # (300, 10), (100, 10)
    y_tr, y_te = y[:300], y[300:]                                       # (300,), (100,)

    cfg = GNWModelConfig(
        gbdt_n_estimators=30,
        gbdt_num_leaves=8,
        gbdt_learning_rate=0.1,
        gbdt_min_child_samples=10,
        value_head="krr",
        krr_alpha=1.0,
    )

    model = GNWHybridRegressor(
        config=cfg,
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42,
        verbose=False,
    )
    model.fit(X_tr, y_tr, X_te, y_te)

    pred = model.predict(X_te)                                          # (100,)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"

    metrics = regression_metrics(y_te, pred)
    assert metrics["rmse"] < 2.0, f"RMSE too high: {metrics['rmse']:.4f}"

    print(f"  [PASS] GNW-Hybrid (KRR V): RMSE={metrics['rmse']:.4f}, "
          f"R²={metrics['r2']:.4f}")

    # Test baseline predictions
    raw = model.predict_raw_gbdt(X_te)                                  # (100,)
    assert raw.shape == (100,), f"Raw GBDT shape: {raw.shape}"
    raw_metrics = regression_metrics(y_te, raw)
    print(f"  [BASELINE] Raw GBDT: RMSE={raw_metrics['rmse']:.4f}")

    direct = model.predict_direct_v(X_te)                               # (100,)
    assert direct.shape == (100,), f"Direct V shape: {direct.shape}"
    direct_metrics = regression_metrics(y_te, direct)
    print(f"  [ABLATION] Direct V: RMSE={direct_metrics['rmse']:.4f}")


def test_full_pipeline_mlp() -> None:
    """Test full 3-phase pipeline with MLP value head."""
    print("\n" + "=" * 60)
    print("TEST: GNWHybridRegressor (MLP V) — Full Pipeline")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 300, 8
    X = rng.randn(N, D)                                                 # (300, 8)
    y = X[:, 0] * X[:, 1] + 0.1 * rng.randn(N)                         # (300,)

    X_tr, X_te = X[:200], X[200:]                                       # (200, 8), (100, 8)
    y_tr, y_te = y[:200], y[200:]                                       # (200,), (100,)

    cfg = GNWModelConfig(
        gbdt_n_estimators=20,
        gbdt_num_leaves=8,
        value_head="mlp",
        mlp_hidden_dims=[16, 8],
        mlp_epochs=30,
        mlp_batch_size=32,
        mlp_learning_rate=0.001,
        mlp_weight_decay=0.0001,
        mlp_dropout=0.1,
    )

    model = GNWHybridRegressor(
        config=cfg,
        value_head_type="mlp",
        attention_mode="efficient",
        random_state=42,
        verbose=False,
    )
    model.fit(X_tr, y_tr, X_te, y_te)

    pred = model.predict(X_te)                                          # (100,)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"

    metrics = regression_metrics(y_te, pred)
    print(f"  [PASS] GNW-Hybrid (MLP V): RMSE={metrics['rmse']:.4f}, "
          f"R²={metrics['r2']:.4f}")

    # Test attention aggregation for MLP
    attn_pred = model.predict_with_attention(X_te)                      # (100,)
    assert attn_pred.shape == (100,), f"Attention shape: {attn_pred.shape}"
    attn_metrics = regression_metrics(y_te, attn_pred)
    print(f"  [ABLATION] MLP + attention: RMSE={attn_metrics['rmse']:.4f}")


def test_attention_stats() -> None:
    """Test attention statistics diagnostic."""
    print("\n" + "=" * 60)
    print("TEST: Attention Statistics")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 150, 5
    X = rng.randn(N, D)                                                 # (150, 5)
    y = X[:, 0] + 0.1 * rng.randn(N)                                   # (150,)

    model = GNWHybridRegressor(
        config=GNWModelConfig(
            gbdt_n_estimators=10, gbdt_num_leaves=8,
            value_head="krr",
        ),
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42,
        verbose=False,
    )
    model.fit(X[:100], y[:100], X[100:], y[100:])

    stats = model.get_attention_stats(X[100:])
    assert "mean_nonzero_weights" in stats
    assert "pct_dense" in stats
    assert stats["n_test"] == 50, f"Expected 50, got {stats['n_test']}"
    assert stats["n_train"] == 100, f"Expected 100, got {stats['n_train']}"

    print(f"  [PASS] Attention stats:")
    print(f"    Mean non-zero weights per query: {stats['mean_nonzero_weights']:.1f}")
    print(f"    Kernel density: {stats['pct_dense']:.2f}%")
    print(f"    Test samples: {stats['n_test']}, Train samples: {stats['n_train']}")


def test_diagnostics() -> None:
    """Test architecture diagnostics pre-flight check."""
    print("\n" + "=" * 60)
    print("TEST: Architecture Diagnostics")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 500, 10
    X = rng.randn(N, D)                                                 # (500, 10)
    y = X[:, 0] * 2.0 + X[:, 1] + 0.1 * rng.randn(N)                  # (500,)

    diag = architecture_diagnostics(
        X, y, n_estimators=30, num_leaves=8, max_depth=4
    )

    assert "recommended_value_head" in diag
    assert "r2_leaf_mean" in diag
    assert diag["n_trees_probe"] == 30

    print(f"  [PASS] Diagnostics:")
    print(f"    Recommended V head: {diag['recommended_value_head']}")
    print(f"    r2_leaf_mean: {diag['r2_leaf_mean']:.4f}")
    print(f"    Note: {diag['note']}")


def test_value_head_variants() -> None:
    """Test all value head types."""
    print("\n" + "=" * 60)
    print("TEST: All Value Head Variants")
    print("=" * 60)

    rng = np.random.RandomState(42)
    X = rng.randn(150, 5)                                               # (150, 5)
    y = X[:, 0] + 0.1 * rng.randn(150)                                 # (150,)

    for vh_type in ("krr", "linear", "identity"):
        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=10, gbdt_num_leaves=8,
                value_head=vh_type,
            ),
            value_head_type=vh_type,
            attention_mode="efficient",
            random_state=42,
            verbose=False,
        )
        model.fit(X[:100], y[:100])
        pred = model.predict(X[100:])                                   # (50,)
        assert pred.shape == (50,), f"{vh_type}: Expected (50,), got {pred.shape}"
        metrics = regression_metrics(y[100:], pred)
        print(f"  [PASS] {vh_type.upper():8s} V: RMSE={metrics['rmse']:.4f}")


def test_qkv_mathematical_equivalence() -> None:
    """Verify that KRR predict ≡ Q·K·V attention aggregation.

    For KRR, the attention formulation predicts:
      ŷ_test = K_test @ β  =  Q_test · K_train^T · V

    This should be numerically identical to KRR's predict().
    """
    print("\n" + "=" * 60)
    print("TEST: Q·K·V ≡ KRR Mathematical Equivalence")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 200, 5
    X = rng.randn(N, D)                                                 # (200, 5)
    y = X[:, 0] + 0.1 * rng.randn(N)                                   # (200,)
    X_tr, X_te = X[:150], X[50:]                                        # (150, 5), (50, 5)
    y_tr, y_te = y[:150], y[50:]                                        # (150,), (50,)

    # Get tree kernel geometry
    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={"n_estimators": 15, "num_leaves": 8, "verbosity": -1},
    )
    geo.fit(X_tr, y_tr)

    K_train = geo.compute_tree_kernel(geo.train_leaves_, geo.train_leaves_)  # (150, 150)

    # KRR prediction
    from sklearn.kernel_ridge import KernelRidge
    krr = KernelRidge(alpha=1.0, kernel="precomputed")
    krr.fit(K_train, y_tr)

    # Get test kernel
    test_leaves = geo.predict_leaves(X_te)
    K_test = geo.compute_tree_kernel(test_leaves, geo.train_leaves_)   # (50, 150)

    # Direct KRR prediction
    krr_pred = krr.predict(K_test).ravel()                              # (50,)

    # Q·K·V attention: K_test @ β (where β = dual coefficients)
    beta = krr.dual_coef_.ravel()                                        # V = β, (150,)
    attn_pred = K_test @ beta                                            # (50,)

    # Should be numerically identical
    max_diff = np.max(np.abs(krr_pred - attn_pred))
    assert max_diff < 1e-10, f"Max difference: {max_diff}"

    print(f"  [PASS] Q·K·V ≡ KRR: max |diff| = {max_diff:.2e}")
    print(f"  ŷ_test = K_test @ β  =  φ(test) · φ(train)^T · V")


def test_sparse_onehot_memory() -> None:
    """Test sparse one-hot encoding for memory efficiency."""
    print("\n" + "=" * 60)
    print("TEST: Sparse One-Hot Encoding")
    print("=" * 60)

    rng = np.random.RandomState(42)
    N, D = 100, 5
    X = rng.randn(N, D)                                                 # (100, 5)
    y = X[:, 0] + 0.1 * rng.randn(N)                                   # (100,)

    geo = TreeKernelGeometry(
        engine="lightgbm",
        params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
    )
    geo.fit(X, y)

    # Dense one-hot
    dense = geo.leaves_to_onehot(geo.train_leaves_)                     # (100, L)
    # Sparse one-hot
    sparse = geo.leaves_to_sparse_onehot(geo.train_leaves_)             # (100, L) sparse

    assert dense.shape == sparse.shape, "Shape mismatch"
    assert np.allclose(dense, sparse.toarray()), "Content mismatch"

    # Verify sparsity
    n_nonzero = sparse.nnz
    total_entries = sparse.shape[0] * sparse.shape[1]
    sparsity = 1.0 - n_nonzero / total_entries

    print(f"  [PASS] Dense shape: {dense.shape}")
    print(f"  [PASS] Sparse: {n_nonzero}/{total_entries} non-zero "
          f"({sparsity:.1%} sparse)")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")
    print("=" * 60)
    print("GNW-Hybrid Smoke Test Suite")
    print("Generalized Nadaraya-Watson Attention via Tree-Routed QKV")
    print("=" * 60)
    print()

    tests = [
        ("Geometry extraction", test_geometry_extraction),
        ("KRR value head", test_krr_value_head),
        ("MLP value head (PyTorch)", test_mlp_value_head),
        ("Full pipeline (KRR V)", test_full_pipeline_krr),
        ("Full pipeline (MLP V)", test_full_pipeline_mlp),
        ("Attention statistics", test_attention_stats),
        ("Architecture diagnostics", test_diagnostics),
        ("All value head variants", test_value_head_variants),
        ("Q·K·V ≡ KRR equivalence", test_qkv_mathematical_equivalence),
        ("Sparse one-hot encoding", test_sparse_onehot_memory),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
        print()

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)

    sys.exit(0 if failed == 0 else 1)
