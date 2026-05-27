"""End-to-end tests for the GNBAttentionModel."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gw_attention.model import GNBAttentionModel


def test_model_fit_predict():
    """Test full pipeline: fit and predict on synthetic data."""
    rng = np.random.RandomState(42)
    X = rng.randn(300, 10)
    y = X[:, 0] + 0.5 * np.sin(X[:, 1]) + 0.1 * rng.randn(300)
    X_tr, X_te = X[:200], X[200:]
    y_tr, y_te = y[:200], y[200:]

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={
            "n_estimators": 30,
            "num_leaves": 8,
            "learning_rate": 0.1,
            "min_child_samples": 10,
            "verbosity": -1,
        },
        value_head_type="krr",
        value_head_params={"alpha": 1.0, "kernel": "rbf"},
        attention_mode="efficient",
        random_state=42,
        verbose=False,
    )
    model.fit(X_tr, y_tr, X_te, y_te)

    pred = model.predict(X_te)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"

    rmse = np.sqrt(np.mean((pred - y_te) ** 2))
    print(f"  [PASS] GNW-Attention (KRR V): RMSE={rmse:.4f}")
    assert rmse < 2.0, f"RMSE too high: {rmse}"


def test_mlp_value_head_variant():
    """Test with MLP value head."""
    rng = np.random.RandomState(42)
    X = rng.randn(200, 8)
    y = X[:, 0] * X[:, 1] + 0.1 * rng.randn(200)
    X_tr, X_te = X[:150], X[50:]
    y_tr, y_te = y[:150], y[50:]

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={
            "n_estimators": 20,
            "num_leaves": 8,
            "learning_rate": 0.1,
            "verbosity": -1,
        },
        value_head_type="mlp",
        value_head_params={
            "hidden_dims": [16, 8],
            "epochs": 30,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "verbose": False,
        },
        attention_mode="efficient",
        random_state=42,
        verbose=False,
    )
    model.fit(X_tr, y_tr, X_te, y_te)

    pred = model.predict(X_te)
    assert pred.shape == (50,), f"Expected (50,), got {pred.shape}"
    rmse = np.sqrt(np.mean((pred - y_te) ** 2))
    print(f"  [PASS] GNW-Attention (MLP V): RMSE={rmse:.4f}")


def test_predict_raw_gbdt():
    """Test raw GBDT prediction (baseline)."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] + 0.1 * rng.randn(100)

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={"n_estimators": 20, "num_leaves": 8, "verbosity": -1},
        value_head_type="krr",
        random_state=42, verbose=False,
    )
    model.fit(X[:80], y[:80], X[80:], y[80:])

    raw = model.predict_raw_gbdt(X[80:])
    assert raw.shape == (20,), f"Expected (20,), got {raw.shape}"
    print(f"  [PASS] Raw GBDT prediction")


def test_predict_direct_v():
    """Test direct V prediction (no attention)."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] + 0.1 * rng.randn(100)

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={"n_estimators": 20, "num_leaves": 8, "verbosity": -1},
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42, verbose=False,
    )
    model.fit(X[:80], y[:80], X[80:], y[80:])

    direct = model.predict_direct_v(X[80:])
    assert direct.shape == (20,), f"Expected (20,), got {direct.shape}"
    print(f"  [PASS] Direct V prediction")


def test_attention_stats():
    """Test attention statistics computation."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] + 0.1 * rng.randn(100)

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        value_head_type="krr",
        attention_mode="efficient",
        random_state=42, verbose=False,
    )
    model.fit(X[:70], y[:70], X[70:], y[70:])

    stats = model.get_attention_stats(X[70:])
    assert "mean_nonzero_weights" in stats
    assert "pct_dense" in stats
    assert stats["n_test"] == 30
    assert stats["n_train"] == 70
    print(f"  [PASS] Attention stats: mean non-zero={stats['mean_nonzero_weights']:.1f}")


def test_linear_value_head():
    """Test with linear value head."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] + 0.1 * rng.randn(100)

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        value_head_type="linear",
        value_head_params={"alpha": 0.1},
        attention_mode="efficient",
        random_state=42, verbose=False,
    )
    model.fit(X[:70], y[:70], X[70:], y[70:])
    pred = model.predict(X[70:])
    assert pred.shape == (30,)
    print(f"  [PASS] Linear value head")


def test_identity_value_head():
    """Test with identity value head."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] + 0.1 * rng.randn(100)

    model = GNBAttentionModel(
        gbdt_engine="lightgbm",
        gbdt_params={"n_estimators": 10, "num_leaves": 8, "verbosity": -1},
        value_head_type="identity",
        attention_mode="efficient",
        random_state=42, verbose=False,
    )
    model.fit(X[:70], y[:70], X[70:], y[70:])
    pred = model.predict(X[70:])
    assert pred.shape == (30,)
    print(f"  [PASS] Identity value head")


if __name__ == "__main__":
    test_model_fit_predict()
    test_mlp_value_head_variant()
    test_predict_raw_gbdt()
    test_predict_direct_v()
    test_attention_stats()
    test_linear_value_head()
    test_identity_value_head()
    print("\nAll model tests passed!")
