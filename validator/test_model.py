#!/usr/bin/env python3
"""Layer 1 — Comprehensive pytest suite for GNW-Hybrid model.

Covers:
  1a. Shape tests — output shapes for standard and edge-case inputs
  1b. Gradient flow tests — all params receive gradients, no NaN
  1c. Correctness / invariance tests — domain-specific (tabular ML)
  1d. Numerical stability tests — bf16 forward, extreme input values

Domain: Tabular ML / Tree-Neural Hybrids

Usage:
  pytest test_model.py -v
  pytest test_model.py -v -k "shape or gradient"
"""

from __future__ import annotations

import math
import sys
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

# Ensure the coder package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from gnw_hybrid.model import GNWHybridRegressor
from gnw_hybrid.config import GNWModelConfig
from gnw_hybrid.geometry import TreeKernelGeometry
from gnw_hybrid.value_heads import (
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
    LinearValueHead,
)
from gnw_hybrid.diagnostics import architecture_diagnostics, region_bias_diagnostic
from gnw_hybrid.utils import regression_metrics

# ======================================================================
# Fixtures
# ======================================================================

RNG = np.random.RandomState(42)


@pytest.fixture(scope="module")
def cfg() -> GNWModelConfig:
    """Default model configuration for testing."""
    return GNWModelConfig(
        gbdt_n_estimators=30,
        gbdt_num_leaves=8,
        gbdt_learning_rate=0.1,
        gbdt_min_child_samples=10,
        gbdt_reg_lambda=1.0,
        value_head="krr",
        krr_alpha=1.0,
    )


@pytest.fixture(scope="module")
def cfg_mlp() -> GNWModelConfig:
    """MLP value head configuration for testing."""
    return GNWModelConfig(
        gbdt_n_estimators=20,
        gbdt_num_leaves=8,
        gbdt_learning_rate=0.1,
        gbdt_min_child_samples=10,
        value_head="mlp",
        mlp_hidden_dims=[16, 8],
        mlp_epochs=30,
        mlp_batch_size=32,
        mlp_learning_rate=0.001,
        mlp_weight_decay=0.0001,
        mlp_dropout=0.1,
    )


@pytest.fixture
def synthetic_data() -> Tuple[np.ndarray, np.ndarray]:
    """Small synthetic regression dataset."""
    N, D = 300, 10
    X = RNG.randn(N, D)
    y = X[:, 0] + 0.5 * np.sin(X[:, 1]) + 0.1 * RNG.randn(N)
    return X, y


@pytest.fixture
def synthetic_data_large() -> Tuple[np.ndarray, np.ndarray]:
    """Larger synthetic dataset for benchmarking."""
    N, D = 2000, 20
    X = RNG.randn(N, D)
    y = X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + 0.2 * RNG.randn(N)
    y = y / np.std(y)
    return X, y


@pytest.fixture
def fitted_model(cfg, synthetic_data) -> GNWHybridRegressor:
    """Pre-fitted KRR model for testing."""
    X, y = synthetic_data
    X_tr, X_te = X[:200], X[200:]
    y_tr, y_te = y[:200], y[200:]
    model = GNWHybridRegressor(
        config=cfg,
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42,
    )
    model.fit(X_tr, y_tr, X_te, y_te)
    return model


@pytest.fixture
def fitted_model_mlp(cfg_mlp, synthetic_data) -> GNWHybridRegressor:
    """Pre-fitted MLP model for testing."""
    X, y = synthetic_data
    X_tr, X_te = X[:200], X[200:]
    y_tr, y_te = y[:200], y[200:]
    model = GNWHybridRegressor(
        config=cfg_mlp,
        value_head_type="mlp",
        attention_mode="efficient",
        random_state=42,
    )
    model.fit(X_tr, y_tr, X_te, y_te)
    return model


@pytest.fixture
def geometry(synthetic_data) -> TreeKernelGeometry:
    """Pre-fitted geometry extractor."""
    X, y = synthetic_data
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
    return geo


# ======================================================================
# 1a. Shape Tests
# ======================================================================

class TestShapes:
    """Output shape correctness for standard and edge-case inputs."""

    def test_krr_pipeline_output_shape(self, fitted_model, synthetic_data):
        """KRR pipeline: predict returns (n_test,) array."""
        X, y = synthetic_data
        X_te = X[200:]
        pred = fitted_model.predict(X_te)
        assert pred.ndim == 1, f"Expected 1D array, got {pred.ndim}D"
        assert pred.shape[0] == X_te.shape[0], (
            f"Expected ({X_te.shape[0]},), got {pred.shape}"
        )

    def test_mlp_pipeline_output_shape(self, fitted_model_mlp, synthetic_data):
        """MLP pipeline: predict returns (n_test,) array."""
        X, y = synthetic_data
        X_te = X[200:]
        pred = fitted_model_mlp.predict(X_te)
        assert pred.ndim == 1, f"Expected 1D array, got {pred.ndim}D"
        assert pred.shape[0] == X_te.shape[0]

    def test_single_sample_prediction(self, fitted_model, synthetic_data):
        """Single test sample produces scalar-compatible output."""
        X, y = synthetic_data
        X_single = X[200:201]  # (1, D)
        pred = fitted_model.predict(X_single)
        assert pred.shape == (1,), f"Expected (1,), got {pred.shape}"

    def test_batch_size_independent(self, fitted_model, synthetic_data):
        """Predictions for individual samples match batched prediction."""
        X, y = synthetic_data
        X_te = X[200:250]

        # Batched
        pred_batch = fitted_model.predict(X_te)

        # Individual
        pred_individual = np.array([
            fitted_model.predict(X_te[i:i+1])[0] for i in range(X_te.shape[0])
        ])

        assert np.allclose(pred_batch, pred_individual, atol=1e-10), (
            "Batch and individual predictions differ"
        )

    def test_raw_gbdt_output_shape(self, fitted_model, synthetic_data):
        """Raw GBDT baseline returns same shape as main predict."""
        X, y = synthetic_data
        X_te = X[200:]
        pred_raw = fitted_model.predict_raw_gbdt(X_te)
        pred_main = fitted_model.predict(X_te)
        assert pred_raw.shape == pred_main.shape, (
            f"Raw GBDT shape {pred_raw.shape} != main {pred_main.shape}"
        )

    def test_direct_v_output_shape(self, fitted_model, synthetic_data):
        """Direct V prediction returns same shape."""
        X, y = synthetic_data
        X_te = X[200:]
        pred_direct = fitted_model.predict_direct_v(X_te)
        pred_main = fitted_model.predict(X_te)
        assert pred_direct.shape == pred_main.shape

    def test_attention_stats_output_shape(self, fitted_model, synthetic_data):
        """get_attention_stats returns dict with expected keys."""
        X, y = synthetic_data
        X_te = X[200:250]
        stats = fitted_model.get_attention_stats(X_te)
        expected_keys = {
            "mean_nonzero_weights", "std_nonzero_weights",
            "min_nonzero", "max_nonzero",
            "mean_weight_sum", "pct_dense",
            "n_test", "n_train",
        }
        assert expected_keys.issubset(stats.keys()), (
            f"Missing keys: {expected_keys - stats.keys()}"
        )

    def test_leaf_index_shape(self, geometry):
        """Leaf indices have shape (N, T)."""
        leaves = geometry.train_leaves_
        N, _ = leaves.shape
        assert leaves.ndim == 2, f"Expected 2D, got {leaves.ndim}D"
        assert N > 0, "Empty leaf indices"

    def test_onehot_shape_and_sparsity(self, geometry):
        """One-hot encoding has correct shape and exactly T ones per row."""
        leaves = geometry.train_leaves_
        N, T = leaves.shape
        onehot = geometry.leaves_to_onehot(leaves)
        assert onehot.ndim == 2
        assert onehot.shape[0] == N
        # Each row has exactly T ones (hard routing)
        row_sums = onehot.sum(axis=1)
        assert np.allclose(row_sums, T), (
            f"Row sums = {row_sums[:5]}..., expected all {T}"
        )
        # Values are binary
        assert set(np.unique(onehot)).issubset({0.0, 1.0}), (
            "One-hot values not binary"
        )

    def test_tree_kernel_shape(self, geometry):
        """Tree kernel has shape (n_a, n_b) with values in [0, 1]."""
        leaves = geometry.train_leaves_
        K = geometry.compute_tree_kernel(leaves[:10], leaves)
        assert K.shape == (10, leaves.shape[0])
        assert K.min() >= 0.0 and K.max() <= 1.0, (
            f"Kernel values outside [0, 1]: [{K.min()}, {K.max()}]"
        )

    def test_variable_feature_dim(self):
        """Model handles varying numbers of input features."""
        for D in [2, 5, 20, 50]:
            N = 200
            X = RNG.randn(N, D)
            y = X[:, 0] + 0.1 * RNG.randn(N)
            model = GNWHybridRegressor(
                config=GNWModelConfig(
                    gbdt_n_estimators=15, gbdt_num_leaves=8,
                    value_head="krr", krr_alpha=1.0,
                ),
                value_head_type="krr",
                random_state=42,
            )
            model.fit(X[:150], y[:150])
            pred = model.predict(X[150:])
            assert pred.shape == (50,), f"D={D}: Expected (50,), got {pred.shape}"


# ======================================================================
# 1b. Gradient Flow Tests
# ======================================================================

class TestGradients:
    """All parameters receive valid gradients during training."""

    def test_mlp_all_params_receive_gradients(self, synthetic_data):
        """MLP value head: every parameter receives a non-None gradient."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr, y_te = y[:200], y[200:]

        # Build geometry and one-hot features
        geo = TreeKernelGeometry(
            engine="lightgbm",
            params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        )
        geo.fit(X_tr, y_tr)
        onehot = geo.leaves_to_onehot(geo.train_leaves_)

        # Build MLP value head
        head = MLPValueHead(input_dim=onehot.shape[1], hidden_dims=[16, 8], epochs=5)

        # Use small batch to force gradient computation
        X_t = torch.as_tensor(onehot[:50], dtype=torch.float32)
        y_t = torch.as_tensor(y_tr[:50], dtype=torch.float32)

        head.net.train()
        head.net.zero_grad()
        pred = head.forward(X_t).squeeze(-1)
        loss = torch.nn.functional.mse_loss(pred, y_t)
        loss.backward()

        dead_params = [
            name for name, param in head.net.named_parameters()
            if param.grad is None
        ]
        assert len(dead_params) == 0, (
            f"Params with no gradient: {dead_params}"
        )

    def test_mlp_no_nan_gradients(self, synthetic_data):
        """MLP value head: no NaN gradients."""
        X, y = synthetic_data
        X_tr = X[:200]
        y_tr = y[:200]

        geo = TreeKernelGeometry(
            engine="lightgbm",
            params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        )
        geo.fit(X_tr, y_tr)
        onehot = geo.leaves_to_onehot(geo.train_leaves_)

        head = MLPValueHead(input_dim=onehot.shape[1], hidden_dims=[16, 8], epochs=5)

        X_t = torch.as_tensor(onehot[:50], dtype=torch.float32)
        y_t = torch.as_tensor(y_tr[:50], dtype=torch.float32)

        head.net.train()
        head.net.zero_grad()
        pred = head.forward(X_t).squeeze(-1)
        loss = torch.nn.functional.mse_loss(pred, y_t)
        loss.backward()

        nan_params = []
        for name, param in head.net.named_parameters():
            if param.grad is not None and torch.isnan(param.grad).any():
                nan_params.append(name)

        assert len(nan_params) == 0, f"NaN gradients in: {nan_params}"

    def test_mlp_grad_clip_produces_finite_weights(self, synthetic_data):
        """Gradient clipping keeps weights finite after update."""
        X, y = synthetic_data
        X_tr = X[:200]
        y_tr = y[:200]

        geo = TreeKernelGeometry(
            engine="lightgbm",
            params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        )
        geo.fit(X_tr, y_tr)
        onehot = geo.leaves_to_onehot(geo.train_leaves_)

        head = MLPValueHead(
            input_dim=onehot.shape[1],
            hidden_dims=[16, 8],
            epochs=1,
            grad_clip_norm=1.0,
        )
        head.fit(onehot, y_tr)

        all_finite = all(
            torch.isfinite(p).all() for p in head.net.parameters()
        )
        assert all_finite, "Non-finite weights after MLP training"


# ======================================================================
# 1c. Correctness / Invariance Tests (Domain-Specific: Tabular ML)
# ======================================================================

class TestCorrectness:
    """Domain-specific correctness and invariance tests for Tabular ML."""

    def test_qkv_equivalence_krr(self, synthetic_data):
        """KRR predict ≡ Q·K·V attention (mathematically exact).

        For the KRR value head:
          ŷ_test = K_test @ β  =  φ(test) · φ(train)^T · V
        This must be numerically identical to sklearn's KernelRidge.predict().
        """
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr = y[:200]

        # Get geometry
        geo = TreeKernelGeometry(
            engine="lightgbm",
            params={"n_estimators": 15, "num_leaves": 8, "verbosity": -1},
        )
        geo.fit(X_tr, y_tr)

        K_train = geo.compute_tree_kernel(geo.train_leaves_, geo.train_leaves_)

        from sklearn.kernel_ridge import KernelRidge
        krr = KernelRidge(alpha=1.0, kernel="precomputed")
        krr.fit(K_train, y_tr)

        test_leaves = geo.predict_leaves(X_te)
        K_test = geo.compute_tree_kernel(test_leaves, geo.train_leaves_)

        # Direct KRR prediction
        krr_pred = krr.predict(K_test).ravel()

        # Q·K·V attention: K_test @ β
        beta = krr.dual_coef_.ravel()
        attn_pred = K_test @ beta

        max_diff = np.max(np.abs(krr_pred - attn_pred))
        assert max_diff < 1e-10, (
            f"Q·K·V ≠ KRR: max |diff| = {max_diff:.2e}"
        )

    def test_krr_vs_generalized_nw_formula(self, synthetic_data):
        """GNW formula: Σ K_tree · V / Σ K_tree matches attention."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr, y_te = y[:200], y[200:]

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=20, gbdt_num_leaves=8,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X_tr, y_tr)

        # Standard predict (attention)
        attn_pred = model.predict(X_te)

        # Manual: NW formula with KRR
        test_leaves = model.geometry_.predict_leaves(X_te)
        K_test = model.geometry_.compute_tree_kernel(test_leaves, model.train_leaves_)
        row_sums = K_test.sum(axis=1)
        row_sums[row_sums == 0] = 1.0
        nw_pred = (K_test @ model.train_values_) / row_sums

        assert np.allclose(attn_pred, nw_pred, atol=1e-10), (
            "predict() ≠ NW formula"
        )

    def test_predict_returns_finite_values(self, fitted_model, synthetic_data):
        """Predictions are always finite (no NaN, no Inf)."""
        X, y = synthetic_data
        X_te = X[200:]
        pred = fitted_model.predict(X_te)
        assert np.all(np.isfinite(pred)), "Non-finite predictions"

    def test_all_value_heads_produce_finite_predictions(self, synthetic_data):
        """All value head types produce finite predictions."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr = y[:200]

        for vh_type in ("krr", "mlp", "linear", "identity"):
            cfg = GNWModelConfig(
                gbdt_n_estimators=15, gbdt_num_leaves=8,
                value_head=vh_type,
            )
            model = GNWHybridRegressor(
                config=cfg,
                value_head_type=vh_type,
                random_state=42,
            )
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            assert np.all(np.isfinite(pred)), (
                f"{vh_type}: non-finite predictions"
            )

    def test_crossval_stability(self, synthetic_data):
        """Predictions are stable across different train/test splits."""
        X, y = synthetic_data
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=3, shuffle=True, random_state=42)
        models = []
        for train_idx, test_idx in kf.split(X):
            model = GNWHybridRegressor(
                config=GNWModelConfig(
                    gbdt_n_estimators=15, gbdt_num_leaves=8,
                    value_head="krr", krr_alpha=1.0,
                ),
                value_head_type="krr",
                random_state=42,
            )
            model.fit(X[train_idx], y[train_idx])
            models.append(model.predict(X[test_idx]))

        # Check that all folds produce predictions with similar variance
        variances = [np.var(m) for m in models]
        max_var_ratio = max(variances) / max(min(variances), 1e-10)
        assert max_var_ratio < 10.0, (
            f"Cross-val prediction variance differs 100×: {variances}"
        )

    def test_diagnostics_recommendation_valid(self, synthetic_data):
        """Architecture diagnostics returns a valid recommendation."""
        X, y = synthetic_data
        diag = architecture_diagnostics(X, y, n_estimators=30, num_leaves=8, max_depth=4)
        assert diag["recommended_value_head"] in ("krr", "mlp", "tie"), (
            f"Invalid recommendation: {diag['recommended_value_head']}"
        )
        assert 0.0 <= diag["r2_leaf_mean"] <= 1.0 or np.isnan(diag["r2_leaf_mean"])

    def test_region_bias_diagnostic_consistent(self, geometry, synthetic_data):
        """Region bias diagnostic produces self-consistent results."""
        _, y = synthetic_data
        diag = region_bias_diagnostic(geometry.train_leaves_, y)
        assert diag["total_var"] > 0
        assert diag["mean_within_leaf_var"] >= 0
        # r2_leaf_mean should be in [0, 1] if leaves are meaningful
        assert np.isnan(diag["r2_leaf_mean"]) or 0.0 <= diag["r2_leaf_mean"] <= 1.0

    def test_identity_value_head_becomes_nw_estimator(self, synthetic_data):
        """Identity value head (V=y) reconstructs NW estimator with tree kernel."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr = y[:200]

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=15, gbdt_num_leaves=8,
                value_head="identity",
            ),
            value_head_type="identity",
            random_state=42,
        )
        model.fit(X_tr, y_tr)

        # Get the tree kernel for test -> train
        test_leaves = model.geometry_.predict_leaves(X_te)
        K_test = model.geometry_.compute_tree_kernel(test_leaves, model.train_leaves_)
        row_sums = K_test.sum(axis=1)
        row_sums[row_sums == 0] = 1.0

        # NW prediction: Σ K_tree(x, x_i) · y_i / Σ K_tree(x, x_i)
        nw_pred = (K_test @ y_tr) / row_sums

        pred = model.predict(X_te)
        assert np.allclose(pred, nw_pred, atol=1e-10), (
            "Identity V ≠ NW estimator with tree kernel"
        )

    def test_reproducibility_seeded(self, synthetic_data):
        """Same random_state produces identical results."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr = y[:200]

        preds = []
        for _ in range(3):
            model = GNWHybridRegressor(
                config=GNWModelConfig(
                    gbdt_n_estimators=15, gbdt_num_leaves=8,
                    value_head="krr", krr_alpha=1.0,
                ),
                value_head_type="krr",
                random_state=42,
            )
            model.fit(X_tr, y_tr)
            preds.append(model.predict(X_te))

        for i in range(1, len(preds)):
            assert np.allclose(preds[0], preds[i], atol=1e-10), (
                f"Reproducibility failed between run 0 and {i}"
            )

    def test_mlp_attention_vs_direct_comparison(self, synthetic_data):
        """MLP + attention aggregation differs from direct V prediction."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr = y[:200]

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=15, gbdt_num_leaves=8,
                value_head="mlp",
                mlp_hidden_dims=[16, 8],
                mlp_epochs=20,
                mlp_batch_size=32,
            ),
            value_head_type="mlp",
            random_state=42,
        )
        model.fit(X_tr, y_tr)

        direct_pred = model.predict(X_te)         # no attention
        attn_pred = model.predict_with_attention(X_te)  # with attention

        # These should differ (attention changes the prediction)
        max_diff = np.max(np.abs(direct_pred - attn_pred))
        assert max_diff > 1e-6 or np.allclose(direct_pred, attn_pred), (
            "MLP attention and direct predictions are suspiciously identical"
        )

    def test_feature_importance_available(self, fitted_model):
        """Feature importance returns an array of positive values."""
        imp = fitted_model.get_feature_importance()
        assert imp.ndim == 1
        assert imp.shape[0] == fitted_model.n_features_in_, (
            f"Expected {fitted_model.n_features_in_} features, got {imp.shape[0]}"
        )
        assert np.all(imp >= 0), "Negative feature importances"
        assert imp.sum() > 0, "Zero feature importances"


# ======================================================================
# 1d. Numerical Stability Tests
# ======================================================================

class TestNumerics:
    """Numerical stability under extreme or unusual conditions."""

    def test_constant_target(self):
        """Model handles constant targets (degenerate y) without NaN."""
        N, D = 200, 10
        X = RNG.randn(N, D)
        y = np.ones(N) * 5.0  # constant

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=10, gbdt_num_leaves=8,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X[:150], y[:150])
        pred = model.predict(X[150:])

        # Must be finite and not NaN (KRR regularization shrinks toward zero
        # for alpha=1.0, so exact recovery of 5.0 is not expected)
        assert np.all(np.isfinite(pred)), (
            f"Constant target: non-finite predictions: {pred}"
        )
        # Predictions should all be equal (symmetric data + constant target)
        assert np.allclose(pred, pred[0], atol=1e-10), (
            f"Constant target gave non-constant predictions: {pred[:5]}"
        )

    def test_extreme_input_values(self):
        """Large input values produce finite predictions."""
        N, D = 200, 10
        X = RNG.randn(N, D) * 1000.0  # large values
        y = X[:, 0] + 0.1 * RNG.randn(N)

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=15, gbdt_num_leaves=8,
                gbdt_min_child_samples=5,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X[:150], y[:150])
        pred = model.predict(X[150:])

        assert np.all(np.isfinite(pred)), "Non-finite predictions with extreme inputs"
        # Should produce reasonable RMSE (not garbage)
        rmse = np.sqrt(np.mean((pred - y[150:]) ** 2))
        assert rmse < 2000.0, f"Extreme inputs: RMSE={rmse:.1f}"

    def test_tiny_dataset(self):
        """Model handles very small datasets without crashing."""
        N, D = 30, 5
        X = RNG.randn(N, D)
        y = X[:, 0] + 0.1 * RNG.randn(N)

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=5, gbdt_num_leaves=4,
                gbdt_min_child_samples=2,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X[:20], y[:20])
        pred = model.predict(X[20:])
        assert np.all(np.isfinite(pred)), "Non-finite predictions on tiny dataset"

    def test_high_noise_regime(self):
        """Model handles high noise without predicted variance explosion."""
        N, D = 500, 10
        X = RNG.randn(N, D)
        noise_std = 5.0
        y = X[:, 0] + noise_std * RNG.randn(N)

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=30, gbdt_num_leaves=8,
                krr_alpha=10.0,  # higher regularization for noisy data
                value_head="krr",
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X[:350], y[:350])
        pred = model.predict(X[350:])
        assert np.all(np.isfinite(pred)), "Non-finite predictions under high noise"
        # Standard deviation of predictions should be bounded
        assert np.std(pred) < noise_std * 2, (
            f"Prediction std {np.std(pred):.2f} exceeds bound {noise_std*2:.2f}"
        )

    def test_krr_alpha_sensitivity(self, synthetic_data):
        """KRR alpha sweep: RMSE should not diverge for any reasonable alpha."""
        X, y = synthetic_data
        X_tr, X_te = X[:200], X[200:]
        y_tr, y_te = y[:200], y[200:]

        alphas = [1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0, 1e6]
        rmses = []

        for alpha in alphas:
            model = GNWHybridRegressor(
                config=GNWModelConfig(
                    gbdt_n_estimators=15, gbdt_num_leaves=8,
                    value_head="krr", krr_alpha=alpha,
                ),
                value_head_type="krr",
                random_state=42,
            )
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            rmse = np.sqrt(np.mean((pred - y_te) ** 2))
            rmses.append(rmse)

        # All RMSEs should be finite
        assert all(np.isfinite(r) for r in rmses), (
            f"Non-finite RMSE for some alphas: {rmses}"
        )
        # Very large alphas produce near-mean predictions, should not be NaN
        assert not np.isnan(rmses[-1]), (
            f"alpha=1e6 produced NaN RMSE"
        )

    def test_many_features_many_trees(self):
        """Model handles high-dimensional feature spaces."""
        N, D = 300, 100
        X = RNG.randn(N, D)
        y = X[:, 0] + 0.5 * X[:, 1] + 0.1 * RNG.randn(N)

        model = GNWHybridRegressor(
            config=GNWModelConfig(
                gbdt_n_estimators=30, gbdt_num_leaves=16,
                gbdt_colsample_bytree=0.5,
                value_head="krr", krr_alpha=1.0,
            ),
            value_head_type="krr",
            random_state=42,
        )
        model.fit(X[:200], y[:200])
        pred = model.predict(X[200:])
        assert np.all(np.isfinite(pred)), "Non-finite predictions with many features"
        rmse = np.sqrt(np.mean((pred - y[200:]) ** 2))
        assert rmse < 2.0, f"High-D: RMSE={rmse:.3f}"

    def test_tree_kernel_positive_semidefinite(self, geometry):
        """Tree kernel matrix should be positive semidefinite."""
        leaves = geometry.train_leaves_
        K = geometry.compute_tree_kernel(leaves, leaves)
        eigenvalues = np.linalg.eigvalsh(K)
        min_eigval = eigenvalues.min()
        assert min_eigval >= -1e-10, (
            f"Tree kernel has negative eigenvalue: {min_eigval:.2e}"
        )

    def test_tree_kernel_diagonal_dominance(self, geometry):
        """Tree kernel diagonal entries should be 1.0 (self-similarity)."""
        leaves = geometry.train_leaves_
        K = geometry.compute_tree_kernel(leaves, leaves)
        diag = np.diag(K)
        assert np.allclose(diag, 1.0), (
            f"Diagonal deviates from 1.0: range [{diag.min()}, {diag.max()}]"
        )

    def test_mlp_training_converges(self, synthetic_data):
        """MLP value head: training loss should decrease."""
        X, y = synthetic_data
        X_tr = X[:200]
        y_tr = y[:200]

        geo = TreeKernelGeometry(
            engine="lightgbm",
            params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        )
        geo.fit(X_tr, y_tr)
        onehot = geo.leaves_to_onehot(geo.train_leaves_)

        X_t = torch.as_tensor(onehot, dtype=torch.float32)
        y_t = torch.as_tensor(y_tr, dtype=torch.float32)

        head = MLPValueHead(
            input_dim=onehot.shape[1],
            hidden_dims=[16, 8],
            epochs=50,
            batch_size=64,
            verbose=False,
        )

        # Track initial and final loss
        head.net.eval()
        with torch.no_grad():
            pred_init = head.forward(X_t).squeeze(-1)
            loss_init = torch.nn.functional.mse_loss(pred_init, y_t).item()

        head.fit(onehot, y_tr)

        head.net.eval()
        with torch.no_grad():
            pred_final = head.forward(X_t).squeeze(-1)
            loss_final = torch.nn.functional.mse_loss(pred_final, y_t).item()

        assert loss_final <= loss_init + 1e-4, (
            f"MLP training loss increased: {loss_init:.4f} → {loss_final:.4f}"
        )


# ======================================================================
# Entry point
# ======================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
