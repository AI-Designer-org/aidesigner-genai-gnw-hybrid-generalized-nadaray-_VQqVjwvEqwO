# GNW-Attention: Generalized Nadaraya-Watson Attention via Tree-Routed QKV

**Decoupling learned geometry (Q/K) from value aggregation (V) using GBDT leaf-routing as a zero-temperature attention mechanism.**

## Core Thesis

Standard Transformer attention is a learned, differentiable form of the **Nadaraya-Watson kernel estimator**:

```
Attention(Q, K, V) = softmax(Q K^T / √d) · V
```
which generalizes the classical NW estimator:
```
f̂(x) = Σᵢ K_θ(x, xᵢ) · yᵢ / Σⱼ K_θ(x, xⱼ)
```

This project replaces the learned softmax kernel with a **hard tree-routing kernel**:

1. **`Q` and `K`** — One-hot leaf-membership vectors extracted from a trained GBDT ensemble. The query/key similarity is the number of trees that co-locate two samples in the same leaf.
2. **`V`** — Learned values fitted by Kernel Ridge Regression (KRR) or a small MLP on the frozen leaf embeddings, replacing the default GBDT leaf scores.
3. **Aggregation** — `pred(x) = Σᵢ K_tree(Q(x), K(xᵢ)) · V(xᵢ) / Σⱼ K_tree(Q(x), K(xⱼ))`, i.e., a zero-temperature Q·K·V attention where the nonlinearity is **entirely front-loaded** in the tree routing.

## Landscape Summary

| Domain | Relevance | Key Prior Work |
|---|---|---|
| **Tabular ML / Tree-Neural Hybrids** | Primary domain | DeepGBM (KDD 2019), NODE (ICLR 2020), T-MLP (KDD 2024) |
| **Kernel Methods** | Tree kernel = proximity kernel | Nadaraya-Watson (1964), Random Forest kernel (Breiman 2001) |
| **Attention Mechanisms** | Aggregation = Transformer attention | Transformer (Vaswani et al., 2017); NW→Attention connection (Czyż 2024) |

## Complexity / Properties

| Component | Time | Space | Parallelism | Key Property |
|---|---|---|---|---|
| GBDT training | O(N·T·d·depth) | O(T·num_leaves) | Low (sequential) | Hard-routed non-linearity |
| Leaf extraction | O(N·T·depth) | O(N·T) | Embarrassingly parallel | Fixed partition after training |
| Tree kernel (efficient) | O(M·T·avg_leaf_size) | O(N·T·num_leaves) index | High | Sub-quadratic, exploits sparsity |
| KRR value head | O(min(N³, N·F²)) | O(N²) kernel | Low (closed form) | Regularized refit |
| MLP value head | O(N·H·epochs) | O(Σ H_i) params | High (batch training) | Flexible nonlinear V |
| Attention aggregation | O(M·N_eff) | O(M) output | Per-query independent | Zero-temperature, no softmax |

*N = training, M = test, T = trees, F = leaf-feature dim, H = hidden dim, N_eff = effective neighborhood size.*

## Known Novelty Gaps

### Gap 1: GBDT as Hard-Attention Q/K Mechanism
- **DeepGBM** (Ke et al., KDD 2019) uses leaf embeddings as NN input but *distills* rather than freezes. Does not frame as QKV attention.
- **This work**: Freezes tree geometry as a proximity kernel; frame as zero-temperature GNW estimator.

### Gap 2: Decoupled Geometry + Value Learning
- **Standard GBDT** couples leaf scores (V) with routing (Q/K) in the same gradient step.
- **This work**: Separates them. Geometry trained by boosting; V refitted via KRR/MLP with regularization.

### Gap 3: Front-Loaded Nonlinearity
- **Transformers**: softmax nonlinearity after QK^T (back-loaded).
- **This work**: Nonlinearity is the hard tree routing, applied *before* value computation.

### Gap 4: Tree-Kernel-Guided Regularized Refit
- **TODO: unverified** — The hypothesis that KRR refit on leaf features + attention aggregation outperforms raw GBDT and plain KRR has not been empirically tested. This is the primary experimental unknown.

## Recommended Direction

**Hypothesis**: A GNW-attention model using tree-routed Q/K with a KRR-refitted V head will outperform (a) raw GBDT, (b) KRR on raw features, and (c) MLP on leaf embeddings (without attention aggregation) on tabular regression tasks with N > 5000.

**Expected behavior**: RMSE improves over raw GBDT on held-out data; attention weights concentrate on semantically similar training samples; gap grows with more trees.

**Falsification**: If across 5+ benchmark datasets (N > 5000) the model does not achieve strictly better RMSE than both raw GBDT and plain KRR on raw features (paired t-test, p < 0.05), the hypothesis is rejected.

## Research Lifecycle Contract

```yaml
task_level: level_1
domain: Tabular ML / Tree-Neural Hybrids
research_question: >-
  Can a zero-temperature attention mechanism, with Q/K defined by GBDT
  leaf-routing and V learned via KRR/MLP on frozen leaf embeddings,
  outperform the raw GBDT and standard kernel regression baselines on
  tabular regression tasks?
novelty_claims:
  - claim: >-
      GBDT leaf memberships can serve as Q/K space in a Nadaraya-Watson
      attention mechanism, with separately learned V.
    status: grounded
    evidence:
      - DeepGBM (Ke et al., KDD 2019) uses leaf embeddings as NN features
      - NW→Attention connection (Czyż, 2024; D2L ch. 10)
  - claim: >-
      Decoupling geometry (tree routing) from values (KRR/MLP refit)
      enables regularized value learning in tree-defined neighborhoods.
    status: grounded
    evidence:
      - Random forest proximity kernels (Breiman, 2001) are valid kernels
      - KRR theory (Shawe-Taylor & Cristianini, 2004)
  - claim: >-
      The zero-temperature, front-loaded nonlinearity of tree-routed
      attention provides a unique inductive bias vs. softmax attention.
    status: hypothesis
    evidence: TODO: unverified
known_related_work:
  - work: DeepGBM (Ke et al., KDD 2019)
    covers: Leaf embedding → NN input
    leaves_open: Distills rather than freezes; no attention framing
  - work: NODE (Popov et al., ICLR 2020)
    covers: Differentiable oblivious trees
    leaves_open: No explicit attention; very high parameter count
  - work: T-MLP (Yan et al., KDD 2024)
    covers: GBDT feature gates + MLP
    leaves_open: GBDT for feature selection, not proximity kernel
  - work: Transformer (Vaswani et al., 2017)
    covers: QKV self-attention with softmax
    leaves_open: Softmax after QK^T; all parameters differentiable
  - work: Transformer + GBDT (arXiv:2502.02672, 2025)
    covers: Transformer features → GBDT predictions
    leaves_open: Opposite ordering; transformer provides attention
baseline_requirements:
  - Raw GBDT (same hyperparams, no refit)
  - KRR on raw input features (no tree embedding)
  - MLP on raw input features (no tree embedding)
  - KRR on leaf embeddings (no attention aggregation)
  - MLP on leaf embeddings (no attention aggregation)
evaluation_requirements:
  - Regression: RMSE, MAE, R² on held-out test set
  - Classification: Accuracy, F1, AUC-ROC (if extended)
  - Statistical significance: paired t-test, 5+ folds
  - Ablation: attention-weighted vs. direct V; KRR vs. MLP V-head
  - Robustness: vary n_trees, num_leaves, KRR alpha, MLP hidden dim
blocking_unknowns:
  - Whether tree kernel attention weights are informative enough
  - Whether KRR/MLP on sparse one-hot leaf features generalizes
  - Whether attention aggregation improves over direct V prediction
claim_status:
  grounded:
    - GBDT leaf embeddings are valid features (DeepGBM)
    - NW→Attention connection is mathematically established
    - Tree kernels are valid positive-definite kernels
  hypotheses:
    - KRR/MLP refit outperforms default GBDT leaf scores in aggregation
    - Front-loaded tree nonlinearity provides unique inductive bias
  TODO_unverified:
    - GNW-attention outperforms raw GBDT + plain KRR on 5+ benchmarks
    - Tree attention weights are semantically interpretable
```

## References

1. Ke, G., et al. (2019). DeepGBM. *KDD 2019*.
2. Popov, S., et al. (2020). NODE. *ICLR 2020*.
3. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS*.
4. Yan, J., et al. (2024). T-MLP. *KDD 2024*.
5. Breiman, L. (2001). Random Forests. *Machine Learning*.
6. Nadaraya, E. A. (1964). On Estimating Regression.
7. Chen, T., & Guestrin, C. (2016). XGBoost. *KDD*.
8. Czyż, P. (2024). From Kernel Regression to the Transformer.
