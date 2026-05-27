"""Pre-flight diagnostics for the GNW-Hybrid architecture.

These diagnostics answer the question "KRR or MLP value head?"
by analyzing the GBDT partition geometry before the full pipeline fit.

Key insight from the research stage:
  - If tree leaves are pure (low within-leaf variance → r2_leaf_mean > 0.85),
    KRR on the tree kernel is sufficient — the RKHS captures the structure.
  - If leaves are impure (high within-leaf variance → r2_leaf_mean < 0.6),
    the MLP's non-linear V captures intra-leaf patterns that KRR misses.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


def region_bias_diagnostic(
    leaf_idx: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """Analyze within-leaf target variance to assess geometry quality.

    For each leaf across all trees, computes the variance of target values
    within that leaf. The ratio of mean within-leaf variance to total
    variance tells us how well the tree partition segments the target
    function.

    Parameters
    ----------
    leaf_idx : ndarray of shape (n_samples, n_trees)
        Leaf indices for training samples.
    y : ndarray of shape (n_samples,)
        Target values.

    Returns
    -------
    diagnostics : dict
        - mean_within_leaf_var: average variance of targets within leaves
        - total_var: total variance of targets
        - r2_leaf_mean: 1 - mean_within_leaf_var / total_var
          (interpretable as: fraction of variance explained by leaf means)
        - n_leaves_analyzed: number of leaves with >1 sample
        - n_empty_leaves: number of leaves with 0 or 1 sample
    """
    y = y.ravel()
    n_trees = leaf_idx.shape[1]

    within_leaf_vars: list = []
    n_empty = 0

    for t in range(n_trees):
        leaves_t = leaf_idx[:, t]
        unique_leaves = np.unique(leaves_t)

        for leaf in unique_leaves:
            mask = leaves_t == leaf
            count = mask.sum()
            if count > 1:
                within_leaf_vars.append(np.var(y[mask], ddof=1))
            else:
                n_empty += 1

    if len(within_leaf_vars) == 0:
        return {
            "mean_within_leaf_var": float("nan"),
            "total_var": float(np.var(y)),
            "r2_leaf_mean": float("nan"),
            "n_leaves_analyzed": 0,
            "n_empty_leaves": n_empty,
        }

    mean_wlv = float(np.mean(within_leaf_vars))
    total_var = float(np.var(y))
    r2 = 1.0 - mean_wlv / total_var if total_var > 0 else 0.0

    return {
        "mean_within_leaf_var": mean_wlv,
        "total_var": total_var,
        "r2_leaf_mean": r2,
        "n_leaves_analyzed": len(within_leaf_vars),
        "n_empty_leaves": n_empty,
    }


def architecture_diagnostics(
    X: np.ndarray,
    y: np.ndarray,
    n_estimators: int = 50,
    num_leaves: int = 15,
    max_depth: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Pre-flight check to recommend optimal architecture.

    Trains a shallow probe GBDT to analyze the geometry before committing
    to the full pipeline. Provides a recommendation for KRR vs. MLP.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    y : ndarray of shape (n_samples,)
    n_estimators : int, default=50
        Number of trees for the probe GBDT.
    num_leaves : int, default=15
        Max leaves per tree for the probe.
    max_depth : int, default=4
        Max tree depth for the probe.
    random_state : int, default=42

    Returns
    -------
    diagnostics : dict
        - recommended_value_head: "krr" | "mlp" | "tie"
        - r2_leaf_mean: fraction of variance explained by leaf means
        - mean_within_leaf_var: average variance within leaves
        - fraction_variance_explained_by_leaves: same as r2_leaf_mean
        - n_trees_probe: number of trees used in probe
        - note: interpretation note
    """
    from .geometry import TreeKernelGeometry

    probe = TreeKernelGeometry(
        engine="lightgbm",
        params={
            "n_estimators": n_estimators,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": 0.1,
            "min_child_samples": 5,
            "verbosity": -1,
        },
        random_state=random_state,
    )
    probe.fit(X, y)

    leaf_idx = probe.train_leaves_  # (N, T)
    diag = region_bias_diagnostic(leaf_idx, y)

    r2 = diag["r2_leaf_mean"]

    # Decision rule (from research findings)
    if np.isnan(r2):
        recommendation = "mlp"  # Conservative default
        note = "Insufficient leaf data for diagnostic; defaulting to MLP."
    elif r2 > 0.85:
        recommendation = "krr"
        note = "Low intra-leaf variance — KRR on tree kernel is likely sufficient."
    elif r2 < 0.60:
        recommendation = "mlp"
        note = "High intra-leaf variance — MLP's non-linear V is recommended."
    else:
        recommendation = "tie"
        note = "Both viable; KRR preferred for parsimony."

    return {
        "recommended_value_head": recommendation,
        "r2_leaf_mean": r2,
        "mean_within_leaf_var": diag["mean_within_leaf_var"],
        "fraction_variance_explained_by_leaves": r2,
        "n_trees_probe": n_estimators,
        "n_leaves_analyzed": diag["n_leaves_analyzed"],
        "n_empty_leaves": diag["n_empty_leaves"],
        "note": note,
    }
