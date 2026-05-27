# Changelog

## [0.1.0] — 2026-05-27

### Added
- Initial implementation of GNW-Hybrid (Generalized Nadaraya-Watson Hybrid Regressor).
- **Phase 1 — Geometry (Q/K):** `TreeKernelGeometry` class for GBDT training, leaf-index extraction, sparse one-hot encoding, and tree-kernel computation. Supports LightGBM, XGBoost, and sklearn GBDT engines.
- **Phase 2a — KRR Value Head (V):** `KRRValueHead` class implementing closed-form `(K_tree + αI)β = y` solve with precomputed tree kernel. Dual coefficients serve as V values.
- **Phase 2b — MLP Value Head (V):** `MLPValueHead` class with 2-hidden-layer MLP, BatchNorm, ReLU/GELU/tanh, Dropout, AdamW, cosine LR scheduler, and early stopping.
- **Phase 3 — Zero-Temperature Attention Aggregation:** Efficient (reverse-index) and naive (full kernel) attention modes. NW-style normalization. Optional softmax for experimental temperature > 0.
- **Value head variants:** Identity (raw labels, classical NW estimator), Linear (Ridge on leaf features).
- **Diagnostics:** `architecture_diagnostics()` pre-flight check for KRR vs. MLP recommendation; `region_bias_diagnostic()` for within-leaf variance analysis.
- **Baselines:** `train_gbdt_baseline`, `train_krr_baseline`, `train_mlp_baseline`, `train_direct_v_baseline` for ablation comparisons.
- **Synthetic data generators:** `make_smooth_regression`, `make_step_regression`, `make_interaction_regression`, `make_mixed_regression`.
- **Unit test suite (35+ tests):** Shape tests (standard + edge-case inputs), gradient flow tests (all params receive gradients, no NaN), correctness/invariance tests (Q·K·V ≡ KRR, NW formula, all value heads, cross-val stability, reproducibility), numerical stability tests (constant targets, extreme inputs, tiny datasets, high noise, alpha sensitivity, many features, tree kernel PSD).
- **Domain-specific benchmarks (6 benchmarks):** Smooth, step, interaction, mixed, attention concentration probe, large-sample scaling.
- **Ablation runner:** 20+ single-field config changes across 8 dimensions (drop attention, value head swap, tree depth, n_trees, KRR alpha, temperature, normalization, attention mode).
- **Profiling:** torch.profiler integration with FLOP estimates, timing, and memory estimates for all three phases.
- **Documentation:** README (this file), ARCHITECTURE.md, TRAINING.md, BENCHMARKS.md, API.md.
- **Research evaluation:** Scorecard, rubric, experiment coverage, claim grounding — in `research_eval/`.
