"""
run_ablation.py — Ablation studies on GNW-Attention components.

A. Value head type × attention (identity, KRR, MLP × with/without attention)
B. Tree depth (2–12)
C. Number of trees (10–500)
D. KRR alpha (regularization)
E. MLP hidden dimension
F. Attention mode (efficient vs naive)

Usage:
    python experiments/run_ablation.py --n-samples 1000
"""

import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import argparse
from gw_attention.model import GNBAttentionModel
from gw_attention.utils import (
    make_interaction_regression, train_val_test_split,
    regression_metrics, evaluate, plot_ablation,
)


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "ablation")


def _run_model(X_tr, y_tr, X_te, y_te, **kwargs):
    try:
        model = GNBAttentionModel(**kwargs)
        X_tr_a, X_val_a, y_tr_a, y_val_a = train_val_test_split(
            X_tr, y_tr, val_size=0.15, test_size=0.0, random_state=42
        )
        # Actually use X_tr as train, X_val won't exist with test_size=0
        X_tr, X_val, y_tr, y_val = train_val_test_split(
            np.vstack([X_tr, X_te[:1]]),  # dummy to avoid 0-size
            np.concatenate([y_tr, y_te[:1]]),
            val_size=0.2, test_size=0.0, random_state=42
        )
        X_tr, X_val = X_tr[:-1], X_val
        y_tr, y_val = y_tr[:-1], y_val
        model.fit(X_tr, y_tr, X_val, y_val)
        yp = model.predict(X_te)
        return evaluate(y_te, yp)
    except Exception as e:
        print(f"    FAILED: {e}")
        return {"rmse": float("nan"), "r2": float("nan")}


def _make_data(n_samples=1000, n_features=20, seed=42):
    X, y = make_interaction_regression(n_samples, n_features, noise=0.1, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_val_test_split(
        X, y, val_size=0.15, test_size=0.2, random_state=seed
    )
    return X_tr, X_te, y_tr, y_te  # no separate val for ablation simplicity


# ======================================================================
# A — Value Head Type × Attention
# ======================================================================
def ablation_value_heads(X_tr, y_tr, X_te, y_te):
    print("\n  --- A: Value Head Type × Attention ---")
    base = dict(gbdt_engine="lightgbm", gbdt_params={
        "n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1,
        "verbosity": -1}, random_state=42, verbose=False)

    variants = {
        "ident+attn": {"value_head_type": "identity", "attention_mode": "efficient"},
        "ident+noattn": {"value_head_type": "identity"},
        "linear+attn": {"value_head_type": "linear",
                        "value_head_params": {"alpha": 1.0},
                        "attention_mode": "efficient"},
        "krr+attn": {"value_head_type": "krr",
                     "value_head_params": {"alpha": 1.0, "kernel": "rbf"},
                     "attention_mode": "efficient"},
        "krr+noattn": {"value_head_type": "krr",
                       "value_head_params": {"alpha": 1.0, "kernel": "rbf"}},
        "mlp+attn": {"value_head_type": "mlp",
                     "value_head_params": {"hidden_dims": [32, 16], "epochs": 80},
                     "attention_mode": "efficient"},
        "mlp+noattn": {"value_head_type": "mlp",
                       "value_head_params": {"hidden_dims": [32, 16], "epochs": 80}},
    }

    results = {}
    for name, v in variants.items():
        m = _run_model(X_tr, y_tr, X_te, y_te, **{**base, **v})
        results[name] = m
        print(f"    {name:<15s}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")

    plot_ablation(results, "Value Head Variant",
                  os.path.join(RESULTS_DIR, "ablation_value_heads.png"),
                  title="A: Value Head × Attention")
    return results


# ======================================================================
# B — Tree Depth
# ======================================================================
def ablation_depth(X_tr, y_tr, X_te, y_te):
    print("\n  --- B: Tree Depth ---")
    base = dict(gbdt_engine="lightgbm", gbdt_params={"n_estimators": 100, "learning_rate": 0.1,
                "verbosity": -1}, value_head_type="krr",
                value_head_params={"alpha": 1.0, "kernel": "rbf"},
                attention_mode="efficient", random_state=42, verbose=False)
    results = {}
    for d in [2, 4, 6, 8, 10, 12]:
        params = {**base}
        params["gbdt_params"] = {**base["gbdt_params"], "num_leaves": min(2**d, 255)}
        m = _run_model(X_tr, y_tr, X_te, y_te, **params)
        results[f"depth={d}"] = m
        print(f"    depth={d:<3d}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")
    plot_ablation(results, "Max Tree Depth",
                  os.path.join(RESULTS_DIR, "ablation_depth.png"),
                  title="B: Tree Depth")
    return results


# ======================================================================
# C — Number of Trees
# ======================================================================
def ablation_n_trees(X_tr, y_tr, X_te, y_te):
    print("\n  --- C: Number of Trees ---")
    base = dict(gbdt_engine="lightgbm", gbdt_params={"num_leaves": 31, "learning_rate": 0.1,
                "verbosity": -1}, value_head_type="krr",
                value_head_params={"alpha": 1.0, "kernel": "rbf"},
                attention_mode="efficient", random_state=42, verbose=False)
    results = {}
    for n in [10, 25, 50, 100, 200, 500]:
        params = {**base}
        params["gbdt_params"] = {**base["gbdt_params"], "n_estimators": n}
        m = _run_model(X_tr, y_tr, X_te, y_te, **params)
        results[f"T={n}"] = m
        print(f"    T={n:<4d}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")
    plot_ablation(results, "Number of Trees",
                  os.path.join(RESULTS_DIR, "ablation_n_trees.png"),
                  title="C: Ensemble Size")
    return results


# ======================================================================
# D — KRR Alpha
# ======================================================================
def ablation_krr_alpha(X_tr, y_tr, X_te, y_te):
    print("\n  --- D: KRR Alpha ---")
    base = dict(gbdt_engine="lightgbm", gbdt_params={"n_estimators": 100, "num_leaves": 31,
                "learning_rate": 0.1, "verbosity": -1},
                value_head_type="krr", kernel="rbf",
                attention_mode="efficient", random_state=42, verbose=False)
    results = {}
    for a in [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]:
        params = {**base}
        params["value_head_params"] = {"alpha": a, "kernel": "rbf"}
        m = _run_model(X_tr, y_tr, X_te, y_te, **params)
        results[f"a={a}"] = m
        print(f"    a={a:<8.4f}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")
    plot_ablation(results, "KRR Alpha (regularization)",
                  os.path.join(RESULTS_DIR, "ablation_krr_alpha.png"),
                  title="D: KRR Regularization")
    return results


# ======================================================================
# E — MLP Hidden Dimension
# ======================================================================
def ablation_mlp_dim(X_tr, y_tr, X_te, y_te):
    print("\n  --- E: MLP Hidden Dimension ---")
    base = dict(gbdt_engine="lightgbm", gbdt_params={"n_estimators": 100, "num_leaves": 31,
                "learning_rate": 0.1, "verbosity": -1},
                value_head_type="mlp", attention_mode="efficient",
                random_state=42, verbose=False)
    results = {}
    for d in [8, 16, 32, 64, 128]:
        params = {**base}
        params["value_head_params"] = {"hidden_dims": [d, d // 2], "epochs": 80,
                                       "learning_rate": 1e-3, "weight_decay": 1e-4}
        m = _run_model(X_tr, y_tr, X_te, y_te, **params)
        results[f"dim={d}"] = m
        print(f"    dim={d:<4d}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")
    plot_ablation(results, "MLP Hidden Dimension",
                  os.path.join(RESULTS_DIR, "ablation_mlp_dim.png"),
                  title="E: MLP Hidden Size")
    return results


# ======================================================================
# Main
# ======================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--n-features", type=int, default=20)
    parser.add_argument("--ablation", type=str, default="all",
                        help="Comma-separated: value_head,depth,n_trees,krr_alpha,mlp_dim")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("  GNW-Attention Ablation Studies")
    print("=" * 60)

    X_tr, X_te, y_tr, y_te = _make_data(args.n_samples, args.n_features)
    print(f"\nData: {args.n_samples} samples, {args.n_features} features")

    ablations = {
        "value_head": ablation_value_heads,
        "depth": ablation_depth,
        "n_trees": ablation_n_trees,
        "krr_alpha": ablation_krr_alpha,
        "mlp_dim": ablation_mlp_dim,
    }

    selected = args.ablation.split(",") if args.ablation != "all" else list(ablations.keys())
    all_results = {}

    for key in selected:
        key = key.strip()
        if key in ablations:
            all_results[key] = ablations[key](X_tr, y_tr, X_te, y_te)

    print(f"\n\n{'='*60}")
    print("  ABLATION SUMMARY (best per axis)")
    print(f"{'='*60}")
    for axis, results in all_results.items():
        valid = {k: v for k, v in results.items() if v["rmse"] == v["rmse"]}
        if valid:
            best = min(valid, key=lambda n: valid[n]["rmse"])
            print(f"  {axis:<15s}  best={best:<20s}  RMSE={valid[best]['rmse']:.4f}")

    save_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, np.floating):
            return float(obj)
        return obj
    with open(save_path, "w") as f:
        json.dump(convert(all_results), f, indent=2)
    print(f"\n  Results saved -> {save_path}")


if __name__ == "__main__":
    main()
