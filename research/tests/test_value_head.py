"""Tests for value heads (KRR, MLP, identity, linear)."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gw_attention.value_head import (
    KRRValueHead,
    MLPValueHead,
    IdentityValueHead,
    LinearValueHead,
)


def test_krr_value_head():
    """Test KRR value head fit and predict."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 20)
    y = X[:, 0] * 2.0 + 0.1 * rng.randn(100)

    head = KRRValueHead(alpha=1.0, kernel="rbf", gamma=0.05)
    head.fit(X, y)

    pred = head.predict(X)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert rmse < 2.0, f"KRR RMSE too high: {rmse}"
    print(f"  [PASS] KRRValueHead: RMSE={rmse:.4f}")


def test_mlp_value_head():
    """Test MLP value head fit and predict."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 10)
    y = X[:, 0] + X[:, 1] + 0.05 * rng.randn(100)

    head = MLPValueHead(
        input_dim=10,
        hidden_dims=[32, 16],
        epochs=50,
        batch_size=32,
        learning_rate=1e-3,
        weight_decay=1e-4,
        verbose=False,
    )
    head.fit(X, y)

    pred = head.predict(X)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert rmse < 1.0, f"MLP RMSE too high: {rmse}"
    print(f"  [PASS] MLPValueHead: RMSE={rmse:.4f}")


def test_identity_value_head():
    """Test identity value head."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    head = IdentityValueHead()
    head.fit(np.zeros((5, 1)), y)
    pred = head.predict(np.zeros((5, 1)))
    assert np.allclose(pred, y), f"Identity should return training labels"
    print(f"  [PASS] IdentityValueHead")


def test_linear_value_head():
    """Test linear value head."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    y = X[:, 0] * 2.0 - X[:, 1] + 0.1 * rng.randn(100)

    head = LinearValueHead(alpha=0.1)
    head.fit(X, y)
    pred = head.predict(X)
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert rmse < 1.0, f"Linear RMSE too high: {rmse}"
    print(f"  [PASS] LinearValueHead: RMSE={rmse:.4f}")


if __name__ == "__main__":
    test_krr_value_head()
    test_mlp_value_head()
    test_identity_value_head()
    test_linear_value_head()
    print("\nAll value head tests passed!")
