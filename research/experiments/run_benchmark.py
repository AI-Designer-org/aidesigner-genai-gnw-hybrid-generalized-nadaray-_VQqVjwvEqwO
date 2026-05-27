"""
run_benchmark.py — Compare GNW-Attention against baselines on real regression datasets.

Benchmarks against: diabetes, california_housing (subsampled), and optionally boston.

Measures split-test RMSE/MAE/R² plus 5-fold cross-validation for key models.

Usage:
    python experiments/run_benchmark.py --datasets diabetes,california_housing
"""

import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import argparse
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing, load_diabetes
from sklearn.kernel_ridge import KernelRidge
from sklearn.neural_network import MLPRegressor

from gw_attention.model import GNBAttentionModel
from gw_attention.utils import regression_metrics, evaluate


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "benchmark")


def load_dataset(name: str, max_samples: int = 5000, seed: int = 42):
    rng = np.random.RandomState(seed)
    if name == "diabetes":
        data = load_diabetes()
    elif name == "california_housing":
        data = fetch_california_housing()
    else:
        raise ValueError(f"Unknown dataset: {name}")
    X, y = data.data, data.target
    if len(X) > max_samples:
        idx = rng.choice(len(X), max_samples, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def run_benchmark(dataset_name: str, cv_folds: int = 5, seed: int = 42):
    print(f"\n{'='*60}")
    print(f"Benchmark: {dataset_name}")
    print(f"{'='*60}")

    X, y = load_dataset(dataset_name)
    print(f"  X: {X.shape}, y: [{y.min():.3f}, {y.max():.3f}]")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_tr_v, X_val, y_tr_v, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15 / 0.8, random_state=seed
    )

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    gbdt_params = {
        "n_estimators": 200,
        "num_leaves": 31,
        "learning_rate": 0.1,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbosity": -1,
    }

    models = {
        "GBDT": GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params=gbdt_params,
            value_head_type="krr",
            value_head_params={"alpha": 1.0, "kernel": "rbf"},
            random_state=seed, verbose=False,
        ),
        "KRR (RBF)": KernelRidge(alpha=0.1, kernel="rbf", gamma=1.0 / X.shape[1]),
        "MLP (64x32)": MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu",
            alpha=0.0001, max_iter=500, random_state=seed, early_stopping=True,
        ),
        "GNW-Attn (KRR V)": GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params=gbdt_params,
            value_head_type="krr",
            value_head_params={"alpha": 1.0, "kernel": "rbf"},
            attention_mode="efficient",
            random_state=seed, verbose=False,
        ),
        "GNW-Attn (MLP V)": GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params=gbdt_params,
            value_head_type="mlp",
            value_head_params={"hidden_dims": [64, 32], "epochs": 100,
                               "learning_rate": 1e-3, "weight_decay": 1e-4},
            attention_mode="efficient",
            random_state=seed, verbose=False,
        ),
        "GNW Direct (KRR)": GNBAttentionModel(
            gbdt_engine="lightgbm",
            gbdt_params=gbdt_params,
            value_head_type="krr",
            value_head_params={"alpha": 1.0, "kernel": "rbf"},
            attention_mode="efficient",
            random_state=seed, verbose=False,
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\n  --- {name} ---")
        try:
            if name.startswith("KRR") or name.startswith("MLP"):
                model.fit(X_tr_s, y_tr)
                yp = model.predict(X_te_s)
            elif name == "GBDT":
                model.fit(X_tr, y_tr, X_val, y_val)
                yp = model.predict_raw_gbdt(X_te)
            elif name == "GNW Direct (KRR)":
                model.fit(X_tr, y_tr, X_val, y_val)
                yp = model.predict_direct_v(X_te)
            else:
                model.fit(X_tr, y_tr, X_val, y_val)
                yp = model.predict(X_te)

            m = regression_metrics(y_te, yp)
            results[name] = m
            print(f"    RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R²={m['r2']:.4f}")
        except Exception as e:
            print(f"    FAILED: {e}")
            results[name] = {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")}

    # Cross-validation for key models
    print(f"\n  --- {cv_folds}-Fold CV ---")
    for name in ["GBDT", "GNW-Attn (KRR V)", "GNW-Attn (MLP V)"]:
        model = models[name]
        if isinstance(model, GNBAttentionModel):
            # Wrap fit/predict for sklearn CV
            class GNWCVWrapper:
                def __init__(self, model):
                    self.model = model
                def fit(self, X, y):
                    X_tr_cv, X_val_cv, y_tr_cv, y_val_cv = train_test_split(
                        X, y, test_size=0.2, random_state=42)
                    self.model.fit(X_tr_cv, y_tr_cv, X_val_cv, y_val_cv)
                    return self
                def predict(self, X):
                    return self.model.predict(X)

            wrapped = GNWCVWrapper(model)

        try:
            if isinstance(model, GNBAttentionModel):
                scores = cross_val_score(
                    wrapped, X, y,
                    cv=KFold(cv_folds, shuffle=True, random_state=seed),
                    scoring="neg_root_mean_squared_error",
                )
            else:
                scores = cross_val_score(
                    model, X, y,
                    cv=KFold(cv_folds, shuffle=True, random_state=seed),
                    scoring="neg_root_mean_squared_error",
                )
            cv_rmse = -scores.mean()
            cv_std = scores.std()
            print(f"    {name:<25s}  CV RMSE = {cv_rmse:.4f} ± {cv_std:.4f}")
        except Exception as e:
            print(f"    {name:<25s}  CV FAILED: {e}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="diabetes,california_housing")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}

    for ds in args.datasets.split(","):
        ds = ds.strip()
        all_results[ds] = run_benchmark(ds, cv_folds=args.cv_folds, seed=args.seed)

    # Summary table
    print(f"\n\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")

    models_to_show = [
        "GBDT", "KRR (RBF)", "MLP (64x32)",
        "GNW Direct (KRR)", "GNW-Attn (KRR V)", "GNW-Attn (MLP V)",
    ]

    for ds in args.datasets.split(","):
        ds = ds.strip()
        print(f"\n  {ds}:")
        print(f"  {'Model':<28s}  {'RMSE':>8s}  {'R²':>8s}")
        print(f"  {'─'*28}  {'─'*8}  {'─'*8}")
        for name in models_to_show:
            m = all_results[ds].get(name, {"rmse": float("nan"), "r2": float("nan")})
            print(f"  {name:<28s}  {m['rmse']:>8.4f}  {m['r2']:>8.4f}")

    save_path = os.path.join(RESULTS_DIR, "benchmark_results.json")
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    with open(save_path, "w") as f:
        json.dump(convert(all_results), f, indent=2)
    print(f"\n  Results saved -> {save_path}")


if __name__ == "__main__":
    main()
