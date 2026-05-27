"""Tests for tree kernel computation and attention aggregation."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.sparse import issparse
from gw_attention.kernel import (
    compute_leaf_cooccurrence,
    build_leaf_index,
    efficient_attention_weights,
    aggregate_values,
    compute_tree_kernel_matrix,
)


def test_compute_leaf_cooccurrence():
    """Test basic co-occurrence computation."""
    train_leaves = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    test_leaves = np.array([[0, 0], [0, 1]], dtype=np.int32)

    kernel = compute_leaf_cooccurrence(train_leaves, test_leaves)
    assert kernel.shape == (2, 4), f"Expected (2, 4), got {kernel.shape}"

    # Test point [0,0] shares 2 trees with train[0] = [0,0]
    assert kernel[0, 0] == 2, f"Expected 2, got {kernel[0, 0]}"
    # Test point [0,0] shares 1 tree with train[1] = [0,1]
    assert kernel[0, 1] == 1, f"Expected 1, got {kernel[0, 1]}"
    # Test point [0,0] shares 0 trees with train[3] = [1,1]
    assert kernel[0, 3] == 0, f"Expected 0, got {kernel[0, 3]}"

    print(f"  [PASS] compute_leaf_cooccurrence: kernel=\n{kernel}")


def test_build_leaf_index():
    """Test reverse leaf index construction."""
    train_leaves = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    leaf_index, n_trees = build_leaf_index(train_leaves)

    assert n_trees == 2, f"Expected 2 trees, got {n_trees}"
    assert 0 in leaf_index, "Tree 0 should be in index"
    assert 1 in leaf_index, "Tree 1 should be in index"
    assert 0 in leaf_index[0], "Leaf 0 in tree 0 should be in index"
    assert 1 in leaf_index[0], "Leaf 1 in tree 0 should be in index"

    # Tree 0, leaf 0 should contain samples [0, 1]
    assert set(leaf_index[0][0]) == {0, 1}, f"Expected {{0, 1}}, got {leaf_index[0][0]}"
    print(f"  [PASS] build_leaf_index: {n_trees} trees, "
          f"leaves per tree: {[len(v) for v in leaf_index[0]]}, {[len(v) for v in leaf_index[1]]}")


def test_efficient_attention_weights():
    """Test efficient sparse attention weight computation."""
    train_leaves = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    test_leaves = np.array([[0, 0], [1, 1]], dtype=np.int32)

    leaf_index, n_trees = build_leaf_index(train_leaves)

    weights = efficient_attention_weights(
        test_leaves, leaf_index, n_trees, n_train=4, normalize=False
    )
    assert issparse(weights), "Expected sparse matrix"
    assert weights.shape == (2, 4), f"Expected (2, 4), got {weights.shape}"

    dense = weights.toarray()
    # Test point [0,0]: shares 2 with train[0], 1 with train[1], 1 with train[2]
    assert dense[0, 0] == 2, f"Expected 2, got {dense[0, 0]}"
    assert dense[0, 3] == 0, f"Expected 0, got {dense[0, 3]}"

    # Test with normalization
    weights_norm = efficient_attention_weights(
        test_leaves, leaf_index, n_trees, n_train=4, normalize=True
    )
    dense_norm = weights_norm.toarray()
    row_sums = dense_norm.sum(axis=1)
    assert np.allclose(row_sums, 1.0), f"Normalized rows should sum to 1, got {row_sums}"

    print(f"  [PASS] efficient_attention_weights: shape={weights.shape}, "
          f"dense=\n{dense}")


def test_aggregate_values():
    """Test value aggregation with attention weights."""
    values = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.array([[2.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0]])

    preds = aggregate_values(weights, values, normalize=True)
    expected_0 = (2 * 1.0 + 1 * 2.0 + 1 * 3.0) / 4.0  # = 1.75
    expected_1 = (2 * 4.0) / 2.0  # = 4.0

    assert np.isclose(preds[0], expected_0), f"Expected {expected_0}, got {preds[0]}"
    assert np.isclose(preds[1], expected_1), f"Expected {expected_1}, got {preds[1]}"

    # Without normalization
    preds_raw = aggregate_values(weights, values, normalize=False)
    assert np.isclose(preds_raw[0], 2*1.0 + 1*2.0 + 1*3.0), f"Got {preds_raw[0]}"

    print(f"  [PASS] aggregate_values: normalized={preds}, raw={preds_raw}")


def test_kernel_matrix():
    """Test full kernel matrix computation."""
    train_leaves = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=np.int32)
    test_leaves = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int32)

    K = compute_tree_kernel_matrix(train_leaves, test_leaves, normalize=True)
    assert K.shape == (2, 4), f"Expected (2, 4), got {K.shape}"
    # [0,0,0] should share all 3 trees with train[0]
    assert np.isclose(K[0, 0], 1.0), f"Expected 1.0, got {K[0, 0]}"
    # [0,0,0] should share 0 trees with train[3]
    assert np.isclose(K[0, 3], 0.0), f"Expected 0.0, got {K[0, 3]}"

    print(f"  [PASS] kernel matrix: K=\n{K}")


if __name__ == "__main__":
    test_compute_leaf_cooccurrence()
    test_build_leaf_index()
    test_efficient_attention_weights()
    test_aggregate_values()
    test_kernel_matrix()
    print("\nAll kernel tests passed!")
