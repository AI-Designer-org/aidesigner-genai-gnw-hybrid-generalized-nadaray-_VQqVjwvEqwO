# GNW-Hybrid Research Quality Rubric

**Model**: GNW-Hybrid (Generalized Nadaraya-Watson Hybrid Regressor)
**Domain**: Tabular ML / Tree-Neural Hybrids
**Task Level**: Level 1 (idea provided — method direction given by the user prompt)

---

## Scoring Scale

| Score | Meaning |
|-------|---------|
| 0 | Not addressed or no artifact exists |
| 1 | Mentioned but unsupported |
| 2 | Partially supported with major gaps |
| 3 | Plausible and minimally supported |
| 4 | Strong, with clear evidence and reproducible checks |
| 5 | Publication-ready for this scaffold's scope |

---

## Dimension 1: Novelty

*Does the architecture present a meaningful new combination of existing ideas?*

| Score | Criteria |
|-------|----------|
| 0 | No novelty claimed or attempted |
| 1 | Claims novelty but no comparison to related work |
| 2 | Related work cited but differentiation is lacking |
| 3 | Clear differentiation from at least one related method |
| 4 | Multiple cited related works systematically compared; known gaps identified |
| 5 | Novelty claims are grounded with formal or empirical evidence of benefit |

### Domain-specific questions for Tabular ML:
- Is the GNW-attention framing (GBDT one-hot → Q/K, KRR/MLP → V) clearly differentiated from DeepGBM (distillation vs. freezing)?
- Is the zero-temperature / front-loaded nonlinearity claim distinguished from standard softmax attention?
- Is the tree-kernel-guided refit distinguished from raw GBDT and standalone KRR?

### Evidence collected:
- [ ] Research README cites 5+ related works with explicit "leaves open" analysis
- [ ] Architecture spec traces every design decision to a novelty claim (grounded/hypothesis)
- [ ] Tests verify that the Q·K·V formulation is mathematically equivalent to KRR
- [ ] Benchmarks compare against raw GBDT, KRR on raw features, MLP on raw features

---

## Dimension 2: Experimental Comprehensiveness

*Does the validation suite convincingly test the architecture's claims?*

| Score | Criteria |
|-------|----------|
| 0 | No experiments |
| 1 | Only smoke tests (shape checks) |
| 2 | Shape + gradient tests; minimal benchmarks |
| 3 | Unit tests + at least one domain benchmark + one baseline comparison |
| 4 | Unit tests + multiple benchmarks + all required baselines + ablations |
| 5 | Full battery: unit tests, domain benchmarks, ablations, profiling, and research scorecard |

### Domain-specific questions for Tabular ML:
- Are the following baselines present: raw GBDT, KRR on raw features, MLP on raw features, KRR on leaf embeddings, MLP on leaf embeddings?
- Are ablations covered: attention vs. direct V, KRR vs. MLP, num_leaves, n_trees, KRR alpha, temperature?
- Are metrics: RMSE, MAE, R², fit time, predict time, attention statistics?
- Are benchmarks diverse: smooth, piecewise-constant, interaction, mixed synthetic tasks?

### Evidence collected:
- [ ] All 5 baselines from research contract implemented
- [ ] At least 4 synthetic benchmarks (smooth, step, interaction, mixed)
- [ ] Ablation runner with 7+ single-field config changes across 8 dimensions
- [ ] Attention concentration probe (non-zero weights, entropy, density)

---

## Dimension 3: Theoretical Foundation

*Are the model's design decisions justified by theory?*

| Score | Criteria |
|-------|----------|
| 0 | No theoretical justification |
| 1 | Ad-hoc justifications without citations |
| 2 | Cites relevant theory but does not connect to design |
| 3 | Clear theoretical justification for most design decisions |
| 4 | Every design decision has a stated inductive bias with theoretical grounding |
| 5 | Formal analysis (e.g., kernel PSD proof, convergence, approximation bounds) |

### Domain-specific questions for Tabular ML:
- Is the tree kernel proven to be positive semidefinite? (Breiman RF kernel)
- Is the NW→Attention connection rigorous? (Czyż 2024, D2L)
- Is the representer theorem invoked to justify KRR in the RKHS?
- Are the computational complexity bounds stated for each phase?

### Evidence collected:
- [ ] Tree kernel PSD tested (eigenvalue check in numerics suite)
- [ ] Q·K·V ≡ KRR equivalence verified (numerical, <1e-10)
- [ ] Complexity table in architecture doc (O(N·T·depth), O(N³), O(T·N))
- [ ] Inductive bias statement for every design decision in ARCHITECTURE.md

---

## Dimension 4: Result Analysis

*Are results properly analyzed, with error bars, significance tests, and interpretation?*

| Score | Criteria |
|-------|----------|
| 0 | No results reported |
| 1 | Raw results without analysis |
| 2 | Results reported with basic metrics but no error quantification |
| 3 | Results with error bars, comparisons across models |
| 4 | Results with statistical significance tests, ablation breakdown, failure analysis |
| 5 | Full analysis: significance, effect sizes, failure modes, sensitivity analysis |

### Domain-specific questions for Tabular ML:
- Are results reported with standard deviation across multiple trials/folds?
- Is there a comparison against a trivial baseline (mean predictor)?
- Is there a failure analysis: when does GNW underperform raw GBDT?

### Evidence collected:
- [ ] Multi-trial benchmarks (3+ trials with mean/std)
- [ ] Ablation results in CSV format
- [ ] Attention statistics (non-zero weights, density, entropy)
- [ ] Profiling data (time, memory, FLOPs)

---

## Dimension 5: Implementation Reproducibility

*Can another researcher reproduce the results using the provided code?*

| Score | Criteria |
|-------|----------|
| 0 | No code |
| 1 | Code exists but is ad-hoc, undocumented |
| 2 | Code with basic documentation and some tests |
| 3 | Structured package with tests, config files, version-locked dependencies |
| 4 | Package + tests + reproducibility script + seed management |
| 5 | Full reproducibility: CI-tested, versioned, documented, seeded end-to-end |

### Evidence collected:
- [ ] Structured Python package (gnw_hybrid/) with __init__.py
- [ ] Config dataclass (GNWModelConfig) with defaults and validation
- [ ] Random seed propagation (all components accept random_state)
- [ ] Smoke test suite (10 tests, all pass)
- [ ] pytest suite with shape, gradients, numerics, correctness tests
- [ ] torch.profiler script for benchmarking

---

## Dimension 6: Writing Readiness

*Is the research presented in a form suitable for a paper, blog post, or technical report?*

| Score | Criteria |
|-------|----------|
| 0 | No documentation |
| 1 | Minimal README |
| 2 | README with architecture diagram and usage |
| 3 | README + architecture doc + docstrings + usage examples |
| 4 | Research README, architecture doc, code docstrings, ablation summary |
| 5 | Publication-quality: abstract, method, results, analysis, and references |

### Evidence collected:
- [ ] Research README with: thesis, landscape, complexity, known gaps, references
- [ ] Architecture doc with: ASCII diagram, pseudocode, traceability table
- [ ] Code docstrings with shape conventions, parameter docs, return types
- [ ] Ablation runner produces CSV output for downstream plotting
- [ ] Research scorecard with blocking gaps and recommended experiments

---

## Overall Assessment

The GNW-Hybrid project presents a **Level 1** (idea-provided) research artifact with a
clear thesis: replacing softmax attention with a hard tree-routing kernel, where GBDT
provides the Q/K geometry and a decoupled value head (KRR/MLP) learns V.

**Strengths**:
- Strong theoretical grounding: NW→Attention connection, tree kernel PSD, representer theorem
- Clean three-phase pipeline with sklearn-compatible API
- Comprehensive ablation infrastructure (7 dimensions across 20+ configurations)
- Multiple baselines implemented (raw GBDT, KRR, MLP, direct V)
- Numerical verification of Q·K·V ≡ KRR equivalence

**Gaps**:
- The primary hypothesis (GNW outperforms raw GBDT + KRR on N > 5000) remains
  `TODO: unverified` — synthetic benchmarks use at most N=2000
- No real-world benchmark datasets (UCI, OpenML, Kaggle)
- The front-loaded nonlinearity claim (vs. softmax) is hypothesis-only
- No statistical significance testing (paired t-test) across folds
