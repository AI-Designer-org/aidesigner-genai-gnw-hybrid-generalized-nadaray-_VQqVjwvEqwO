# Experiment Coverage — GNW-Hybrid

## Upstream Requirements vs. Implemented Evidence

### Baselines Required by Research Contract

| Baseline | Required | Implemented | File | Verified |
|----------|----------|-------------|------|----------|
| Raw GBDT (same hyperparams, no refit) | Yes | `train_gbdt_baseline()` in `baselines.py` | `baselines.py:21` | Smoke test passes |
| KRR on raw input features (no tree embedding) | Yes | `train_krr_baseline()` in `baselines.py` | `baselines.py:79` | Smoke test passes |
| MLP on raw input features (no tree embedding) | Yes | `train_mlp_baseline()` in `baselines.py` | `baselines.py:118` | Smoke test passes |
| KRR on leaf embeddings (no attention aggregation) | Yes | `train_direct_v_baseline(value_head_type='krr')` | `baselines.py:173` | Smoke test passes |
| MLP on leaf embeddings (no attention aggregation) | Yes | `train_direct_v_baseline(value_head_type='mlp')` | `baselines.py:173` | Smoke test passes |

### Evaluation Requirements

| Requirement | Implemented | Location |
|-------------|-------------|----------|
| RMSE on held-out test set | Yes | `utils.py:regression_metrics()` → `test_benchmarks.py` benchmarks |
| MAE on held-out test set | Yes | Same |
| R² on held-out test set | Yes | Same |
| Statistical significance (paired t-test, 5+ folds) | **No** | TODO: no significance testing implemented |
| Ablation: attention-weighted vs. direct V | Yes | `ablation_runner.py:71-82` (drop_attention_krr, drop_attention_mlp) |
| Ablation: KRR vs. MLP V-head | Yes | `ablation_runner.py:85-98` (value_head_krr, value_head_mlp) |
| Robustness: vary n_trees | Yes | `ablation_runner.py:114-128` (n_trees_10 through n_trees_500) |
| Robustness: vary num_leaves | Yes | `ablation_runner.py:103-116` (num_leaves_7 through num_leaves_63) |
| Robustness: vary KRR alpha | Yes | `ablation_runner.py:131-150` (krr_alpha_0.01 through krr_alpha_100) |
| Robustness: vary MLP hidden dim | **No** | Not explicitly in ablation table |

### Single-Field Ablations Proposed by Architect

| Ablation | Config Field | Baseline | Ablated | Implemented | File |
|----------|-------------|----------|---------|-------------|------|
| Drop attention → direct V prediction | value_head + predict mode | attention | direct V | Yes | `ablation_runner.py` |
| Swap KRR ↔ MLP value head | value_head | krr | mlp | Yes | `ablation_runner.py` |
| Vary tree depth / leaf count | gbdt_num_leaves | 31 | {7,15,31,63} | Yes (4 levels) | `ablation_runner.py` |
| Vary number of trees | gbdt_n_estimators | 200 | {10,50,200,500} | Yes (4 levels) | `ablation_runner.py` |
| KRR alpha sensitivity | krr_alpha | 1.0 | {0.01,0.1,1.0,10.0,100.0} | Yes (5 levels) | `ablation_runner.py` |
| Temperature (softmax diagnostic) | temperature | 0.0 | {0.0,0.5,1.0} | Yes (3 levels) | `ablation_runner.py` |
| Position encoding augmentation | N/A | N/A | N/A | **No** | Experimental, not in core spec |

### Synthetic Benchmarks Implemented

| Benchmark | Type | Metrics | Prior Results from Research Stage |
|-----------|------|---------|-----------------------------------|
| Smooth linear regression | Synthetic | RMSE, MAE, R², fit time | GNW-MLP RMSE ~0.243 vs GBDT 0.262 |
| Step (piecewise constant) | Synthetic | RMSE, MAE, R², fit time | GBDT wins (0.159) — tree-friendly |
| Multiplicative interactions | Synthetic | RMSE, MAE, R², fit time | All ~0.70-0.72 RMSE (high-noise) |
| Mixed (smooth + step) | Synthetic | RMSE, MAE, R², fit time | GNW-MLP ≈ GBDT (~0.239) |
| Attention concentration probe | Synthetic | non-zero weights, density, entropy | New — no prior results |
| Large-scale scaling | Synthetic | fit time, RMSE, throughput | New — no prior results |

### What's Missing

| Gap | Priority | Action Required |
|-----|----------|-----------------|
| Real-world benchmark datasets (UCI, OpenML, Kaggle) | P0 | Add UCI regression datasets: diabetes, wine, boston; OpenML: pol, elevators |
| Cross-validation with statistical significance | P0 | Implement k-fold CV with paired t-test between GNW and each baseline |
| MLP hidden dim ablation | P1 | Add mlp_hidden_dims sweep to ablation table |
| Learning curves (training loss vs. epoch) | P1 | Export MLP training history |
| Failure analysis (when does GNW lose?) | P2 | Compare RMSE ratios across benchmarks; identify where GNW underperforms |
| Classification benchmarks | P2 | Extend for binary/multiclass classification with appropriate metrics |
| Real-world baseline performance numbers | P0 | Run all baselines on benchmark datasets and record in scorecard |

### Can the Benchmark Suite Distinguish the Proposed Architecture from a Trivial Baseline?

**Yes, partially.**

- The identity value head (V=y) implements the classical NW estimator with the tree kernel.
  Comparing GNW-KRR (learned V) vs. GNW-Identity (NW estimator) directly tests whether
  the learned value head improves over the trivial baseline.

- The step benchmark tests whether GNW can match GBDT on tree-friendly functions.
  If GNW performs near-identically to raw GBDT here, the refit is not adding useful
  signal; if GNW performs worse, the refit is losing the tree's piecewise-constant inductive bias.

- The large-scale benchmark tests whether GNW scales to N > 5000 without memory/time
  explosion (O(N³) KRR solve is the bottleneck).

**Limitation**: The benchmarks do not include a truly "trivial" baseline (e.g., predicting
the training mean for all test samples). Adding such a baseline would provide a floor
for interpretability of RMSE values.
