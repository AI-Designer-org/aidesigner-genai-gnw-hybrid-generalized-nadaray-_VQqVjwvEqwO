#!/usr/bin/env python3
"""Layer 3 — Ablation Runner for GNW-Hybrid.

Each ablation is a single-field GNWModelConfig change, ordered by
"kill the novelty first" priority.

Ablations:
  1. Drop attention → direct V prediction (no top-level aggregation)
  2. Swap KRR ↔ MLP value head
  3. Vary tree depth / leaf count (num_leaves)
  4. Vary number of trees (n_estimators)
  5. KRR alpha sensitivity
  6. Temperature: zero-temperature vs. softmax attention
  7. Normalization: with vs. without attention normalization

Usage:
  python ablation_runner.py
  python ablation_runner.py --quick
  python ablation_runner.py --output ablation_results.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "coder"))

from gnw_hybrid.model import GNWHybridRegressor
from gnw_hybrid.config import GNWModelConfig
from gnw_hybrid.utils import (
    regression_metrics,
    train_val_test_split,
    make_smooth_regression,
    make_step_regression,
    make_interaction_regression,
    make_mixed_regression,
)


# ======================================================================
# Ablation Definitions
# ======================================================================

ABLATION_TABLE = {
    # Ablation 1: Drop attention aggregation → direct V prediction
    "drop_attention_krr": {
        "description": "KRR value head without attention aggregation (direct V prediction)",
        "config_mod": lambda cfg: cfg,
        "predict_mode": "direct_v",
        "hypothesis": "Attention aggregation improves over direct V(phi(x)) prediction",
    },
    "drop_attention_mlp": {
        "description": "MLP value head without attention aggregation (direct V prediction)",
        "config_mod": lambda cfg: GNWModelConfig(
            **{k: v for k, v in cfg.__dict__.items()
               if k in GNWModelConfig.__dataclass_fields__}  # shallow copy
        ),
        "predict_mode": "direct_v",
        "hypothesis": "Attention aggregation improves over direct V(phi(x)) prediction",
    },

    # Ablation 2: Swap KRR ↔ MLP value head
    "value_head_krr": {
        "description": "KRR value head on tree kernel",
        "config_mod": lambda cfg: copy.copy(cfg),
        "predict_mode": "attention",
        "hypothesis": "KRR provides optimal V for tree-kernel RKHS",
    },
    "value_head_mlp": {
        "description": "MLP value head on one-hot leaf features",
        "config_mod": lambda cfg: _modify_config(cfg, value_head="mlp"),
        "predict_mode": "attention",
        "hypothesis": "MLP captures non-linear intra-leaf patterns better than KRR",
    },
    "value_head_linear": {
        "description": "Linear (Ridge) value head on one-hot leaf features",
        "config_mod": lambda cfg: _modify_config(cfg, value_head="linear"),
        "predict_mode": "attention",
        "hypothesis": "Linear V on leaf features is a cheap baseline",
    },
    "value_head_identity": {
        "description": "Identity V (raw labels) — classical NW estimator",
        "config_mod": lambda cfg: _modify_config(cfg, value_head="identity"),
        "predict_mode": "attention",
        "hypothesis": "Learned V improves over raw tree-kernel NW estimator",
    },

    # Ablation 3: Vary tree depth / leaf count
    "num_leaves_7": {
        "description": "Shallow trees (num_leaves=7)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_num_leaves=7),
        "predict_mode": "attention",
        "hypothesis": "Shallow trees produce coarse partition → higher RMSE",
    },
    "num_leaves_15": {
        "description": "Medium trees (num_leaves=15)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_num_leaves=15),
        "predict_mode": "attention",
        "hypothesis": "Medium trees balance refinement vs. overfitting",
    },
    "num_leaves_31": {
        "description": "Default trees (num_leaves=31)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_num_leaves=31),
        "predict_mode": "attention",
        "hypothesis": "Default depth gives reasonable partition",
    },
    "num_leaves_63": {
        "description": "Deep trees (num_leaves=63)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_num_leaves=63),
        "predict_mode": "attention",
        "hypothesis": "Deep trees may overfit the partition",
    },

    # Ablation 4: Vary number of trees
    "n_trees_10": {
        "description": "Few trees (n_estimators=10)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_n_estimators=10),
        "predict_mode": "attention",
        "hypothesis": "Very few trees → quantized kernel → poor KRR",
    },
    "n_trees_50": {
        "description": "Moderate trees (n_estimators=50)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_n_estimators=50),
        "predict_mode": "attention",
        "hypothesis": "50 trees gives a smoother kernel",
    },
    "n_trees_200": {
        "description": "Default trees (n_estimators=200)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_n_estimators=200),
        "predict_mode": "attention",
        "hypothesis": "200 trees should saturate performance",
    },
    "n_trees_500": {
        "description": "Many trees (n_estimators=500)",
        "config_mod": lambda cfg: _modify_config(cfg, gbdt_n_estimators=500),
        "predict_mode": "attention",
        "hypothesis": "500 trees → very smooth kernel, may diffuse attention",
    },

    # Ablation 5: KRR alpha sensitivity
    "krr_alpha_0.01": {
        "description": "Weak regularization (alpha=0.01)",
        "config_mod": lambda cfg: _modify_config(cfg, krr_alpha=0.01, value_head="krr"),
        "predict_mode": "attention",
        "hypothesis": "Under-regularized KRR overfits tree kernel",
    },
    "krr_alpha_0.1": {
        "description": "Light regularization (alpha=0.1)",
        "config_mod": lambda cfg: _modify_config(cfg, krr_alpha=0.1, value_head="krr"),
        "predict_mode": "attention",
        "hypothesis": "Light regularization may improve fit",
    },
    "krr_alpha_1.0": {
        "description": "Default regularization (alpha=1.0)",
        "config_mod": lambda cfg: _modify_config(cfg, krr_alpha=1.0, value_head="krr"),
        "predict_mode": "attention",
        "hypothesis": "Default alpha balances fit vs. regularization",
    },
    "krr_alpha_10.0": {
        "description": "Strong regularization (alpha=10.0)",
        "config_mod": lambda cfg: _modify_config(cfg, krr_alpha=10.0, value_head="krr"),
        "predict_mode": "attention",
        "hypothesis": "Over-regularized KRR underfits",
    },
    "krr_alpha_100.0": {
        "description": "Very strong regularization (alpha=100.0)",
        "config_mod": lambda cfg: _modify_config(cfg, krr_alpha=100.0, value_head="krr"),
        "predict_mode": "attention",
        "hypothesis": "Severely regularized → near-mean predictions",
    },

    # Ablation 6: Temperature (diagnostic)
    "temperature_0.0": {
        "description": "Zero-temperature (hard routing, default)",
        "config_mod": lambda cfg: _modify_config(cfg, temperature=0.0),
        "predict_mode": "attention",
        "hypothesis": "Hard routing concentrates attention signal",
    },
    "temperature_0.5": {
        "description": "Softmax temperature=0.5 (near-hard)",
        "config_mod": lambda cfg: _modify_config(cfg, temperature=0.5, attention_normalization="softmax"),
        "predict_mode": "attention",
        "hypothesis": "Low softmax temp ≈ hard routing",
    },
    "temperature_1.0": {
        "description": "Softmax temperature=1.0 (standard attention)",
        "config_mod": lambda cfg: _modify_config(cfg, temperature=1.0, attention_normalization="softmax"),
        "predict_mode": "attention",
        "hypothesis": "Softmax diffuses attention weights → worse RMSE",
    },

    # Ablation 7: Normalization
    "normalize_off": {
        "description": "No attention normalization",
        "config_mod": lambda cfg: copy.copy(cfg),
        "predict_mode": "unnormalized",
        "hypothesis": "Unnormalized attention may degrade on varying leaf occupancy",
    },

    # Ablation 8: Attention mode (efficient vs naive)
    "attention_mode_naive": {
        "description": "Naive O(N_test * N_train) attention (not index-based)",
        "config_mod": lambda cfg: copy.copy(cfg),
        "predict_mode": "attention_naive",
        "hypothesis": "Naive and efficient modes produce identical predictions",
    },
}


def _modify_config(cfg: GNWModelConfig, **kwargs) -> GNWModelConfig:
    """Create a modified copy of the config with overrides."""
    params = {
        k: v for k, v in cfg.__dict__.items() if k in GNWModelConfig.__dataclass_fields__
    }
    params.update(kwargs)
    return GNWModelConfig(**params)


# ======================================================================
# Ablation Runner
# ======================================================================

def run_ablation(
    ablation_name: str,
    ablation_def: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a single ablation configuration and return metrics."""
    base_cfg = GNWModelConfig(
        gbdt_n_estimators=100,
        gbdt_num_leaves=31,
        gbdt_learning_rate=0.1,
        gbdt_min_child_samples=20,
        value_head="krr",
        krr_alpha=1.0,
        mlp_hidden_dims=[64, 32],
        mlp_epochs=50,
        mlp_batch_size=128,
    )

    cfg = ablation_def["config_mod"](base_cfg)
    predict_mode = ablation_def["predict_mode"]

    # Determine value_head_type from config
    vh_type = getattr(cfg, "value_head", "krr")

    # Build model
    model = GNWHybridRegressor(
        config=cfg,
        value_head_type=vh_type,
        attention_mode="efficient" if predict_mode != "attention_naive" else "naive",
        random_state=seed,
    )

    t0 = time.time()
    model.fit(X_train, y_train, X_val, y_val)
    fit_time = time.time() - t0

    # Predict using specified mode
    t0 = time.time()
    if predict_mode == "direct_v":
        if hasattr(model, "predict_direct_v"):
            pred = model.predict_direct_v(X_test)
        else:
            pred = model.predict(X_test)
    elif predict_mode == "unnormalized":
        # Set normalize_attention temporarily
        model.normalize_attention = False
        pred = model.predict(X_test)
        model.normalize_attention = True
    elif predict_mode == "attention_naive":
        model.attention_mode = "naive"
        pred = model.predict(X_test)
        model.attention_mode = "efficient"
    else:
        pred = model.predict(X_test)
    predict_time = time.time() - t0

    metrics = regression_metrics(y_test, pred)

    return {
        "ablation": ablation_name,
        "description": ablation_def["description"],
        "value_head": cfg.value_head,
        "n_trees": cfg.gbdt_n_estimators,
        "num_leaves": cfg.gbdt_num_leaves,
        "krr_alpha": getattr(cfg, "krr_alpha", float("nan")),
        "temperature": cfg.temperature,
        "predict_mode": predict_mode,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "fit_time_s": fit_time,
        "predict_time_s": predict_time,
    }


def run_all_ablations(
    datasets: Dict[str, Tuple[np.ndarray, np.ndarray]],
    quick: bool = False,
) -> List[Dict[str, Any]]:
    """Run all ablations across all datasets."""
    all_results = []

    ablation_names = list(ABLATION_TABLE.keys())

    # In quick mode, run only the most informative ablations
    if quick:
        ablation_names = [
            "drop_attention_krr", "value_head_krr", "value_head_mlp",
            "num_leaves_31", "n_trees_200", "krr_alpha_1.0",
        ]

    for dataset_name, (X, y) in datasets.items():
        print(f"\n{'=' * 60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'=' * 60}")

        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, random_state=42
        )
        print(f"  Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

        for ablation_name in ablation_names:
            ablation_def = ABLATION_TABLE[ablation_name]
            result = run_ablation(
                f"{dataset_name}/{ablation_name}",
                ablation_def,
                X_train, y_train,
                X_val, y_val,
                X_test, y_test,
            )
            result["dataset"] = dataset_name
            all_results.append(result)

            print(f"  [{ablation_name:30s}] RMSE={result['rmse']:.4f}, "
                  f"R²={result['r2']:.4f}, fit={result['fit_time_s']:.1f}s")

    return all_results


# ======================================================================
# Default Datasets
# ======================================================================

def get_default_datasets(quick: bool = False) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Create default benchmark datasets."""
    n = 500 if quick else 2000
    return {
        "smooth": make_smooth_regression(n_samples=n, noise=0.1),
        "step": make_step_regression(n_samples=n, noise=0.1),
        "interaction": make_interaction_regression(n_samples=n, noise=0.1),
        "mixed": make_mixed_regression(n_samples=n, noise=0.1),
    }


def save_results(results: List[Dict[str, Any]], path: str) -> None:
    """Save ablation results to CSV."""
    if not results:
        print("No results to save.")
        return
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nResults saved to {path}")


# ======================================================================
# Main
# ======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GNW-Hybrid Ablation Runner")
    parser.add_argument("--quick", action="store_true", help="Run only key ablations")
    parser.add_argument("--output", type=str, default="ablation_results.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    print("=" * 72)
    print("GNW-Hybrid Ablation Runner")
    print("Generalized Nadaraya-Watson Attention via Tree-Routed QKV")
    print("=" * 72)

    datasets = get_default_datasets(quick=args.quick)
    results = run_all_ablations(datasets, quick=args.quick)
    save_results(results, args.output)

    # Print summary
    print("\n" + "=" * 72)
    print("Ablation Summary (mean RMSE by ablation and dataset)")
    print("=" * 72)
    from collections import defaultdict
    by_ablation: Dict[str, Dict[str, float]] = defaultdict(dict)
    for r in results:
        name = r["ablation"].split("/", 1)[1]
        by_ablation[name][r["dataset"]] = r["rmse"]

    if by_ablation:
        datasets_seen = sorted(set(
            r["dataset"] for r in results
        ))
        header = f"{'Ablation':<30s}" + "".join(f"{d:<14s}" for d in datasets_seen)
        print(header)
        print("-" * len(header))
        for name in sorted(by_ablation.keys()):
            vals = by_ablation[name]
            row = f"{name:<30s}"
            for d in datasets_seen:
                row += f"{vals.get(d, float('nan')):<14.4f}"
            print(row)
