"""Tree kernel computation and zero-temperature attention aggregation.

Implements the core Q·K·T attention mechanism where:
- Q(x) = one-hot leaf embedding of the query sample
- K(x_i) = one-hot leaf embedding of training sample i
- The kernel K_tree(x, x_i) = <Q(x), K(x_i)> = number of shared leaves
- Attention weights are normalized via division by sum (zero-temperature:
  no softmax, no temperature parameter).

Both a naive O(M·N·T) dense computation and an efficient O(M·N_eff)
sparse computation are provided.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, issparse
from typing import Dict, Optional, Tuple


def compute_leaf_cooccurrence(
    train_leaves: np.ndarray,
    test_leaves: np.ndarray,
) -> np.ndarray:
    """Compute co-occurrence (shared-leaf count) between train and test points.

    This is the tree kernel: K(x, x') = number of trees where x and x'
    fall into the same leaf.

    Parameters
    ----------
    train_leaves : ndarray of shape (n_train, n_trees)
        Leaf indices for training set.
    test_leaves : ndarray of shape (n_test, n_trees)
        Leaf indices for test set.

    Returns
    -------
    kernel : ndarray of shape (n_test, n_train)
        Co-occurrence counts. Entry (i, j) = number of shared leaves
        between test sample i and training sample j.
    """
    n_train, n_trees = train_leaves.shape
    n_test = test_leaves.shape[0]
    kernel = np.zeros((n_test, n_train), dtype=np.float32)

    for t in range(n_trees):
        # Broadcasting comparison: (n_test, 1) == (n_train,) -> (n_test, n_train)
        kernel += (test_leaves[:, [t]] == train_leaves[:, t]).astype(np.float32)

    return kernel


def build_leaf_index(
    train_leaves: np.ndarray,
) -> Tuple[Dict[int, Dict[int, np.ndarray]], int]:
    """Build a reverse index mapping (tree, leaf) -> training sample indices.

    This enables O(1) lookup of which training samples share a given leaf
    with a query point, avoiding the O(N·T) scan per test sample.

    Parameters
    ----------
    train_leaves : ndarray of shape (n_train, n_trees)
        Leaf indices for training set.

    Returns
    -------
    leaf_index : dict
        Mapping leaf_index[tree_idx][leaf_idx] -> ndarray of sample indices.
    n_trees : int
        Number of trees.
    """
    n_train, n_trees = train_leaves.shape
    leaf_index: Dict[int, Dict[int, np.ndarray]] = {}

    for t in range(n_trees):
        # Group sample indices by leaf for this tree
        leaf_to_samples: Dict[int, list] = {}
        leaves_t = train_leaves[:, t]
        for i in range(n_train):
            leaf = int(leaves_t[i])
            if leaf not in leaf_to_samples:
                leaf_to_samples[leaf] = []
            leaf_to_samples[leaf].append(i)

        # Convert to numpy arrays for fast indexing
        leaf_index[t] = {
            leaf: np.array(indices, dtype=np.int32)
            for leaf, indices in leaf_to_samples.items()
        }

    return leaf_index, n_trees


def efficient_attention_weights(
    test_leaves: np.ndarray,
    leaf_index: Dict[int, Dict[int, np.ndarray]],
    n_trees: int,
    n_train: int,
    normalize: bool = True,
    min_cooccurrence: int = 1,
) -> csr_matrix:
    """Compute sparse attention weight matrix using the leaf index.

    For each test sample, only training samples that co-occur in at least
    `min_cooccurrence` leaves receive non-zero weight. This exploits the
    sparsity of the tree kernel.

    Parameters
    ----------
    test_leaves : ndarray of shape (n_test, n_trees)
        Leaf indices for test set.
    leaf_index : dict
        Pre-built index from `build_leaf_index`.
    n_trees : int
        Number of trees.
    n_train : int
        Number of training samples.
    normalize : bool, default=True
        If True, divide each row by its sum (making weights sum to 1).
    min_cooccurrence : int, default=1
        Minimum shared leaves for a non-zero weight.

    Returns
    -------
    weight_matrix : csr_matrix of shape (n_test, n_train)
        Sparse attention weight matrix.
    """
    n_test = test_leaves.shape[0]

    # Build COO format entries
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i in range(n_test):
        # Accumulate co-occurrence counts across trees
        seen: Dict[int, int] = {}
        for t in range(n_trees):
            leaf = int(test_leaves[i, t])
            tree_map = leaf_index.get(t, {})
            if leaf in tree_map:
                for j in tree_map[leaf]:
                    seen[j] = seen.get(j, 0) + 1

        # Filter by min_cooccurrence
        for j, count in seen.items():
            if count >= min_cooccurrence:
                rows.append(i)
                cols.append(j)
                data.append(float(count))

    weights = csr_matrix(
        (data, (rows, cols)),
        shape=(n_test, n_train),
        dtype=np.float32,
    )

    if normalize:
        _row_normalize(weights)

    return weights


def _row_normalize(mat: csr_matrix) -> None:
    """In-place row-wise L1 normalization of a CSR matrix."""
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    # Avoid division by zero
    row_sums[row_sums == 0] = 1.0
    # Build diagonal scaling matrix
    inv_sums = 1.0 / row_sums
    diag = csr_matrix(
        (inv_sums, (range(len(inv_sums)), range(len(inv_sums)))),
        shape=(mat.shape[0], mat.shape[0]),
    )
    # mat = diag @ mat  (in-place via __imul__ doesn't work for this)
    # Instead, multiply rows directly
    mat.data[:] = mat.data * inv_sums[mat.indices.astype(np.intp)]  # type: ignore


def aggregate_values(
    weights: np.ndarray,
    values: np.ndarray,
    normalize: bool = True,
) -> np.ndarray:
    """Aggregate V values using attention weights (Nadaraya-Watson step).

    Parameters
    ----------
    weights : ndarray of shape (n_test, n_train) or (n_train,)
        Attention weight matrix or single-query vector.
        Can be dense or sparse (scipy.sparse).
    values : ndarray of shape (n_train,)
        V values for each training sample.
    normalize : bool, default=True
        If True, divide each prediction by the sum of its weights
        (proper NW estimator).

    Returns
    -------
    predictions : ndarray of shape (n_test,)
        NW-aggregated predictions.
    """
    values = np.asarray(values, dtype=np.float64).ravel()

    if issparse(weights):
        predictions = weights @ values
        if normalize:
            row_sums = np.asarray(weights.sum(axis=1)).ravel()
            row_sums[row_sums == 0] = 1.0
            predictions = predictions / row_sums
        return predictions

    weights = np.asarray(weights, dtype=np.float64)

    if weights.ndim == 1:
        # Single query
        weights = weights.ravel()
        w_sum = np.sum(weights)
        if w_sum == 0:
            return np.array([0.0])
        pred = np.dot(weights, values)
        if normalize:
            pred /= w_sum
        return np.array([pred])

    # Multi-query matrix
    predictions = weights @ values
    if normalize:
        row_sums = np.sum(weights, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        predictions = predictions / row_sums.ravel()

    return predictions


def compute_tree_kernel_matrix(
    train_leaves: np.ndarray,
    test_leaves: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> np.ndarray:
    """Compute the full tree kernel matrix.

    Parameters
    ----------
    train_leaves : ndarray of shape (n_train, n_trees)
        Training leaf indices.
    test_leaves : ndarray of shape (n_test, n_trees), optional
        Test leaf indices. If None, compute the train-to-train kernel.
    normalize : bool, default=True
        If True, normalize by number of trees so kernel values are in [0, 1].

    Returns
    -------
    kernel_matrix : ndarray of shape (n_test or n_train, n_train)
        Tree kernel matrix.
    """
    if test_leaves is None:
        test_leaves = train_leaves

    kernel = compute_leaf_cooccurrence(train_leaves, test_leaves)

    if normalize:
        kernel = kernel / float(train_leaves.shape[1])

    return kernel
