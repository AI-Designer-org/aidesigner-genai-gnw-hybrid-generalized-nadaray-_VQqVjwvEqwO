# Claim Grounding — GNW-Hybrid

Every research claim below is mapped to a source file, function/class, test command, ablation result, profiler output, or `TODO: unverified`.

---

## 1. Novelty Claims

### Claim 1.1: GBDT leaf memberships serve as Q/K space

**Status**: Grounded  
**Evidence**:
- Source: `geometry.py` — `TreeKernelGeometry` class extracts per-sample, per-tree leaf indices; `leaves_to_onehot()` converts to sparse Q/K vectors
- Test: `test_model.py::TestShapes::test_onehot_shape_and_sparsity` — verifies exactly T non-zero entries per row (hard routing)
- Test: `test_model.py::TestShapes::test_tree_kernel_shape` — verifies K(x,x') = (1/T)·shared_leaves is in [0,1]
- Benchmark: `test_benchmarks.py::benchmark_attention_concentration` — probes whether attention weights are non-trivial
- Reference: DeepGBM (Ke et al., KDD 2019) uses leaf embeddings as NN features; this work freezes rather than distills

### Claim 1.2: Decoupled geometry (tree routing) from values (KRR/MLP refit)

**Status**: Grounded  
**Evidence**:
- Source: `model.py::GNWHybridRegressor.fit()` — Phase 1 trains GBDT → Phase 2 discards leaf scores → fits KRR/MLP on frozen features
- Source: `value_heads.py::KRRValueHead` — fits on precomputed kernel matrix, not raw GBDT leaf scores
- Source: `baselines.py::train_direct_v_baseline()` — explicit V-only prediction (no attention aggregation)
- Ablation: `ablation_runner.py::ABLATION_TABLE["drop_attention_krr"]` — tests whether attention aggregation improves over direct V prediction
- Test: `test_model.py::TestCorrectness::test_identity_value_head_becomes_nw_estimator` — verifies identity V produces NW estimator
- Reference: Random forest proximity kernels (Breiman, 2001) are valid kernels; KRR theory (Shawe-Taylor & Cristianini, 2004)

### Claim 1.3: Zero-temperature, front-loaded nonlinearity

**Status**: Hypothesis (TODO: unverified)  
**Evidence**:
- Source: `config.py::GNWModelConfig` — `temperature=0.0` default; `attention_normalization="kernel"` (not softmax)
- Source: `model.py::GNWHybridRegressor.predict()` — no softmax applied to tree kernel weights
- Source: `model.py::GNWHybridRegressor.predict_with_attention()` — NW formulation without temperature
- Ablation: `ablation_runner.py::ABLATION_TABLE["temperature_0.0"]`, `["temperature_0.5"]`, `["temperature_1.0"]` — **defined but softmax integration at predict() level is partial**
- Gap: `TODO: unverified` — no empirical comparison of zero-temp vs. softmax on a real benchmark

---

## 2. Performance Claims

### Claim 2.1: GNW-attention outperforms raw GBDT on heterogeneous functions

**Status**: TODO: unverified  
**Evidence**:
- Benchmark: `test_benchmarks.py::benchmark_interaction_regression` — tests multiplicative interactions that GBDT may struggle with
- Benchmark: `test_benchmarks.py::benchmark_smooth_regression` — tests smooth functions where GBDT is suboptimal
- Ablation: `ablation_runner.py` — all ablations produce result CSVs for comparison
- Research stage results: `research/results_ablation.csv` — GNW-MLP ≈ 0.243 vs GBDT 0.262 on smooth+interaction task
- **Gap**: Results are on synthetic N=2000, not real-world N > 5000 as required by contract

### Claim 2.2: KRR/MLP refit on tree kernel outperforms default GBDT leaf scores

**Status**: Hypothesis  
**Evidence**:
- Source: `value_heads.py::KRRValueHead` — solves (K+αI)β=y; the dual coefficients β are the V
- Source: `value_heads.py::MLPValueHead` — learns non-linear V(φ(x)) on one-hot leaf features
- Ablation: `ablation_runner.py::ABLATION_TABLE["value_head_identity"]` — identity V is equivalent to default GBDT aggregation
- Research stage results: GNW-MLP ≈ GBDT on piecewise constant (0.163 vs 0.159) — refit does NOT lose to raw GBDT on tree-friendly tasks
- **Gap**: Direct comparison of refit V vs. raw GBDT leaf scores needs systematic evaluation

### Claim 2.3: MLP value head outperforms KRR on high within-leaf variance

**Status**: Hypothesis  
**Evidence**:
- Diagnostics: `diagnostics.py::architecture_diagnostics()` — recommends MLP when r2_leaf_mean < 0.60
- Diagnostics: `diagnostics.py::region_bias_diagnostic()` — computes within-leaf variance statistics
- Test: `test_model.py::TestCorrectness::test_diagnostics_recommendation_valid` — verifies recommendation is valid
- Research stage finding: r2_leaf_mean ranges 0.26-0.49 across all synthetic datasets → **MLP recommended everywhere**
- Ablation: `ablation_runner.py::ABLATION_TABLE["value_head_krr"]`, `["value_head_mlp"]` — allows head-to-head comparison

---

## 3. Correctness Claims

### Claim 3.1: Q·K·V ≡ KRR predict (mathematical equivalence)

**Status**: Grounded (verified numerically)  
**Evidence**:
- Test: `test_model.py::TestCorrectness::test_qkv_equivalence_krr` — `max|KRR_predict - K_test@β| < 1e-10`
- Test: `test_model.py::TestCorrectness::test_krr_vs_generalized_nw_formula` — `predict()` matches NW formula
- Source: `value_heads.py::KRRValueHead.predict_with_kernel()` — `ŷ = K_test @ dual_coef_`
- Source: `geometry.py::TreeKernelGeometry.compute_tree_kernel()` — K(x,x') = (1/T)·Σ 𝟙[leaf_t(x)==leaf_t(x')]

### Claim 3.2: Tree kernel is positive semidefinite

**Status**: Grounded (verified numerically)  
**Evidence**:
- Test: `test_model.py::TestNumerics::test_tree_kernel_positive_semidefinite` — all eigenvalues ≥ -1e-10
- Test: `test_model.py::TestNumerics::test_tree_kernel_diagonal_dominance` — diagonal entries are 1.0
- Test: `test_model.py::TestShapes::test_tree_kernel_shape` — values in [0,1]

### Claim 3.3: One-hot leaf encoding has exactly T non-zeros per sample

**Status**: Grounded (verified)  
**Evidence**:
- Test: `test_model.py::TestShapes::test_onehot_shape_and_sparsity` — row sums = n_trees
- Test: `test_model.py::TestShapes::test_leaf_index_shape` — leaf indices are (N, T)
- Source: `geometry.py::leaves_to_onehot()` — one column per leaf per tree set to 1.0

### Claim 3.4: All value heads produce finite predictions

**Status**: Grounded (verified)  
**Evidence**:
- Test: `test_model.py::TestCorrectness::test_all_value_heads_produce_finite_predictions` — all 4 head types tested
- Test: `test_model.py::TestCorrectness::test_predict_returns_finite_values` — KRR predictions are finite
- Test: `test_model.py::TestNumerics::test_extreme_input_values` — large inputs produce finite predictions

---

## 4. Baseline Status

| Baseline | Expected | Actual Status | Verification |
|----------|----------|--------------|-------------|
| Raw GBDT | Baseline RMSE | Implemented, runnable | `test_benchmarks.py` includes Raw-GBDT column |
| KRR (raw features) | Baseline RMSE | Implemented, runnable | `test_benchmarks.py` includes KRR-Raw column |
| MLP (raw features) | Baseline RMSE | Implemented, runnable | `test_benchmarks.py` includes MLP-Raw column |
| KRR (leaf embeddings, no attention) | Direct V ablation | Implemented, runnable | `baselines.py::train_direct_v_baseline('krr')` |
| MLP (leaf embeddings, no attention) | Direct V ablation | Implemented, runnable | `baselines.py::train_direct_v_baseline('mlp')` |

---

## 5. Ungrounded Claims / Gaps

| Claim | Issue | Required for grounding |
|-------|-------|----------------------|
| GNW outperforms baselines on N > 5000 | No real data, N < 10000 in benchmarks | Run benchmarks on UCI/OpenML datasets with N > 5000 |
| Front-loaded nonlinearity is beneficial | No comparison to softmax alternative | Implement softmax attention in predict() and compare RMSE |
| Attention weights are semantically interpretable | No qualitative analysis | Inspect attention weights; verify semantically similar training samples get high attention |
| GNW generalizes to classification | No classification tests | Add binary/multiclass classification mode with appropriate metrics |
| MLP value head handles rare leaf patterns | No test for rare-leaf generalization | Construct test with rare leaf assignments and measure MLP vs. KRR extrapolation |

---

## Grounding Key

```
Source file:line        — Code that implements the claim
Test::test_name         — pytest verification
Benchmark::name         — Benchmark that measures the claim
Ablation::name          — Ablation that tests a sub-claim
Research stage evidence — Prior results from the ml-research stage
TODO: unverified         — Claim made but not yet empirically demonstrated
```
