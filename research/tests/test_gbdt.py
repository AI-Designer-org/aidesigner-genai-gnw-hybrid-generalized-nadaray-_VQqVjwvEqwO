"""Tests for the GBDT wrapper / LeafExtractor."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from gw_attention.gbdt import LeafExtractor


def test_leaf_extractor_fit():
    """Test basic GBDT training and leaf extraction."""
    rng = np.random.RandomState(42)
    X = rng.randn(200, 10)
    y = X[:, 0] * 2.0 + X[:, 1] * (-1.0) + 0.1 * rng.randn(200)

    ext = LeafExtractor(engine="lightgbm", params={
        "n_estimators": 20, "num_leaves": 8, "learning_rate": 0.1,
        "min_child_samples": 5, "verbosity": -1,
    })
    ext.fit(X, y)
    assert ext.model is not None, "Model should be fitted"
    assert ext.n_trees_ == 20, f"Expected 20 trees, got {ext.n_trees_}"
    print(f"  [PASS] LeafExtractor fit: {ext.n_trees_} trees")


def test_predict_leaves():
    """Test leaf index prediction."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 10)
    y = X[:, 0] + 0.1 * rng.randn(100)

    ext = LeafExtractor(engine="lightgbm", params={
        "n_estimators": 10, "num_leaves": 8, "learning_rate": 0.1,
        "verbosity": -1,
    })
    ext.fit(X, y)

    leaves = ext.predict_leaves(X)
    assert leaves.shape == (100, 10), f"Expected (100, 10), got {leaves.shape}"
    assert leaves.dtype in (np.int32, np.int64), f"Expected integer dtype, got {leaves.dtype}"
    assert leaves.min() >= 0, "Leaf indices should be non-negative"
    print(f"  [PASS] predict_leaves: shape={leaves.shape}, range=[{leaves.min()}, {leaves.max()}]")


def test_onehot_conversion():
    """Test one-hot feature conversion from leaf indices."""
    rng = np.random.RandomState(42)
    X = rng.randn(50, 10)
    y = X[:, 0] + 0.1 * rng.randn(50)

    ext = LeafExtractor(engine="lightgbm", params={
        "n_estimators": 5, "num_leaves": 8, "learning_rate": 0.1,
        "verbosity": -1,
    })
    ext.fit(X, y)

    leaves = ext.predict_leaves(X)
    onehot = ext.leaves_to_onehot(leaves)

    assert onehot.shape[0] == 50, f"Expected 50 samples, got {onehot.shape[0]}"
    assert onehot.shape[1] > 0, "One-hot should have positive dimension"
    # Each row should sum to n_trees (one 1 per tree)
    row_sums = onehot.sum(axis=1)
    assert np.allclose(row_sums, 5), f"Expected row sums = 5, got {row_sums[:5]}"
    print(f"  [PASS] onehot conversion: shape={onehot.shape}, row sums={row_sums[:5]}")


def test_prediction():
    """Test that fitted model can predict."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 10)
    y = X[:, 0] * 2.0 + 0.1 * rng.randn(100)

    ext = LeafExtractor(engine="lightgbm", params={
        "n_estimators": 20, "num_leaves": 8, "learning_rate": 0.1,
        "verbosity": -1,
    })
    ext.fit(X, y)
    pred = ext.predict(X)
    assert pred.shape == (100,), f"Expected (100,), got {pred.shape}"
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    assert rmpe < 5.0, f"RMSE too high: {rmse}"
    print(f"  [PASS] prediction: RMSE={rmse:.4f}")


if __name__ == "__main__":
    test_leaf_extractor_fit()
    test_predict_leaves()
    test_onehot_conversion()
    test_prediction()
    print("\nAll GBDT tests passed!")
