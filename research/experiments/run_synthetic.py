"""
run_synthetic.py — Validate GNW-Attention on synthetic functions with known ground truth.

Compares GNW-Attention (KRR/MLP value heads) against GBDT, KRR, and MLP baselines
on 4 synthetic function types: smooth, step, interaction, and mixed.

Usage:
    python experiments/run_synthetic.py --n-samples 2000 --n-trials 5
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import argparse
from gw_attention.model import GNBAttentionModel
from gw_attention.utils import (
    make_smooth_regression,
    make_step_regression,
    make_interaction_regression,
    make_mixed_regression,
    train_val_test_split,
    regression_metrics,
    evaluate,
    ResultsTracker,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def train_baseline_krr(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    Xt = scaler.transform(X_test)
    model = KernelRidge(alpha=1.0, kernel="rbf", gamma=1.0 / X_train.shape[1])
    model.fit(Xs, y_train)
    return evaluate(y_test, model.predict(Xt))


def train_baseline_mlp(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train)
    Xt = scaler.transform(X_test)
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32), activation="relu",
        alpha=0.0001, max_iter=500, random_state=42, early_stopping=True,
    )
    model.fit(Xs, y_train)
    return evaluate(y_test, model.predict(Xt))


def run_experiment(dataset_name, X, y, tracker, gbdt_params, n_trials=3, verbose=True):
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name} | N={X.shape[0]} | D={X.shape[1]}")
    print(f"{'='*60}")

    for trial in range(n_trials):
        seed = 42 + trial
        X_tr, X_val, X_te, y_tr, y_val, y_te = train_val_test_split(
            X, y, val_size=0.15, test_size=0.15, random_state=seed
        )

        print(f"\n  Trial {trial+1}/{n_trials} (seed={seed})")

        # --- Baselines ---
        krr_m = train_baseline_krr(X_tr, y_tr, X_te, y_te)
        tracker.add("KRR (raw)", dataset_name, krr_m)
        print(f"  KRR (raw):    RMSE={krr_m['rmse']:.4f}  R²={krr_m['r2']:.4f}")

        mlp_m = train_baseline_mlp(X_tr, y_tr, X_te, y_te)
        tracker.add("MLP (raw)", dataset_name, mlp_m)
        print(f"  MLP (raw):    RMSE={mlp_m['rmse']:.4f}  R²={mlp_m['r2']:.4f}")

        # --- GNW-Attention (KRR V-head) ---
        gnw_krr = GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params={**gbdt_params, "seed": seed, "verbosity": -1},
            value_head_type="krr",
            value_head_params={"alpha": 1.0, "kernel": "rbf"},
            attention_mode="efficient",
            random_state=seed, verbose=False,
        )
        gnw_krr.fit(X_tr, y_tr, X_val, y_val)
        pk = gnw_krr.predict(X_te)
        mk = regression_metrics(y_te, pk)
        tracker.add("GNW-Attn (KRR V)", dataset_name, mk, {"trial": trial, "seed": seed})
        print(f"  GNW-Attn KRR: RMSE={mk['rmse']:.4f}  R²={mk['r2']:.4f}")

        # --- GNW-Attention (MLP V-head) ---
        gnw_mlp = GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params={**gbdt_params, "seed": seed, "verbosity": -1},
            value_head_type="mlp",
            value_head_params={"hidden_dims": [64, 32], "epochs": 100,
                               "learning_rate": 1e-3, "weight_decay": 1e-4},
            attention_mode="efficient",
            random_state=seed, verbose=False,
        )
        gnw_mlp.fit(X_tr, y_tr, X_val, y_val)
        pm = gnw_mlp.predict(X_te)
        mm = regression_metrics(y_te, pm)
        tracker.add("GNW-Attn (MLP V)", dataset_name, mm, {"trial": trial, "seed": seed})
        print(f"  GNW-Attn MLP: RMSE={mm['rmse']:.4f}  R²={mm['r2']:.4f}")

        # --- Raw GBDT ---
        pr = gnw_krr.predict_raw_gbdt(X_te)
        mr = regression_metrics(y_te, pr)
        tracker.add("Raw GBDT", dataset_name, mr)
        print(f"  Raw GBDT:    RMSE={mr['rmse']:.4f}  R²={mr['r2']:.4f}")

        # --- Direct V (no attention) ---
        pd = gnw_krr.predict_direct_v(X_te)
        md = regression_metrics(y_te, pd)
        tracker.add("GNW Direct (no attn)", dataset_name, md)
        print(f"  GNW Direct:  RMSE={md['rmse']:.4f}  R²={md['r2']:.4f}")

        # Attention diagnostics
        stats = gnw_krr.get_attention_stats(X_te)
        print(f"  Attn: {stats['mean_nonzero_weights']:.1f} non-zero/query "
              f"(density {stats['pct_dense']:.4f}%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--n-features", type=int, default=20)
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--n-trials", type=int, default=3)
    parser.add_argument("--n-trees", type=int, default=100)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    gbdt_params = {
        "n_estimators": args.n_trees,
        "num_leaves": args.num_leaves,
        "learning_rate": 0.1,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    }

    tracker = ResultsTracker()
    datasets = {
        "smooth": make_smooth_regression(args.n_samples, args.n_features, args.noise),
        "step": make_step_regression(args.n_samples, args.n_features, args.noise),
        "interaction": make_interaction_regression(args.n_samples, args.n_features, args.noise),
        "mixed": make_mixed_regression(args.n_samples, args.n_features, args.noise),
    }

    for name, (X, y) in datasets.items():
        run_experiment(name, X, y, tracker, gbdt_params,
                       n_trials=args.n_trials)

    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(tracker.summary())

    if args.output:
        tracker.save(args.output)


if __name__ == "__main__":
    main()
