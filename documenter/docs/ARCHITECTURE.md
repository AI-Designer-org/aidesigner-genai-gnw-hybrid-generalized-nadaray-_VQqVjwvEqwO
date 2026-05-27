# Architecture

## 1. Motivation

Transformer attention (`softmax(Q·K^T/√d)·V`) is universally recognized as a differentiable form of the Nadaraya-Watson kernel estimator (Czyż, 2024; D2L ch. 10). But the softmax nonlinearity is back-loaded — it happens *after* the Q·K dot product, and every parameter in the Q, K, V projections is learned end-to-end by gradient descent. This coupling means the geometry (what is similar to what) and the values (what to aggregate) are simultaneously optimized, making it hard to impose structure on either.

In tabular domains, gradient-boosted decision trees (GBDTs) are the dominant paradigm (Chen & Guestrin, 2016; Ke et al., 2017). Tree ensembles learn hard, axis-aligned, piecewise-constant partitions of the input space that adapt greedily to the target function. DeepGBM (Ke et al., KDD 2019) showed that the leaf embeddings from a GBDT can be used as neural network features, but it distills the tree ensemble rather than freezing it, and it does not frame the operation as QKV attention.

**This work tests the following hypothesis**: If we train a GBDT to extract a partition geometry, freeze it, and then replace the default leaf scores with a separately learned value representation (via KRR or a small MLP), the resulting Nadaraya-Watson estimator — with the tree kernel as the similarity and the learned V as the value — can outperform both the raw GBDT and standalone kernel methods on tabular regression tasks.

The architecture explicitly mirrors a Transformer attention head but substitutes:
- **Q and K** (learned projections) → one-hot leaf membership vectors from a frozen GBDT
- **softmax temperature** (learned or fixed) → zero-temperature hard routing
- **V** (learned linear projection) → KRR dual coefficients or MLP output
- **Back-loaded nonlinearity** (softmax after Q·K) → front-loaded nonlinearity (tree splits before aggregation)

## 2. At a glance

```
                           ┌─────────────┐
                           │  Input (X)  │
                           │ (B, n_feat) │
                           └──────┬──────┘
                                  │
                                  ▼
┌══════════════════════════════════════════════════════════════════════════┐
║  PHASE 1 — GEOMETRY LEARNING (Q & K) — TRAINED ONCE, THEN FROZEN       ║
║                                                                         ║
║  ┌─────────────────────────────────────────────────────────────────┐   ║
║  │  GBDT Ensemble (LightGBM)                                      │   ║
║  │  n_estimators × Decision Trees                                 │   ║
║  │                                                                 │   ║
║  │   Tree 1         Tree 2                Tree T                   │   ║
║  │   ┌───┐          ┌───┐                ┌───┐                     │   ║
║  │   │ x │          │ x │                │ x │                     │   ║
║  │  /    \         /    \              /    \                      │   ║
║  │ l1   l2        l1   l3            l2   l5                      │   ║
║  │  ↑     ↑        ↑     ↑            ↑     ↑                      │   ║
║  │  Q₁   K₁        Q₂   K₂            Q₃   K₃                     │   ║
║  └─────────────────────────────────────────────────────────────────┘   ║
║                                                                         ║
║  Output: φ(x) = [leaf₁(x), leaf₂(x), ..., leaf_T(x)] ∈ ℕ^T            ║
║          → one-hot encoding dim = Σₜ num_leaves_t = L                  ║
║                                                                         ║
║  Tree Kernel:  K_tree(x, x') = (1/T) Σₜ 𝟙[leafₜ(x) == leafₜ(x')]     ║
║                                                                         ║
║  This is the QUERY (Q) and KEY (K) representation:                     ║
║    Q_test  = φ(X_test)  ∈ ℝ^{M×L}  (sparse one-hot row per sample)    ║
║    K_train = φ(X_train) ∈ ℝ^{N×L}  (sparse one-hot row per sample)    ║
╚══════════════════════════════════════════════════════════════════════════╝
                                  │
                                  ▼
┌══════════════════════════════════════════════════════════════════════════┐
║  PHASE 2 — VALUE LEARNING (V) — TRAINED ON FROZEN φ(x)                 ║
║                                                                         ║
║  ┌────────────────────┐       ┌────────────────────┐                   ║
║  │  Option A: KRR     │       │  Option B: MLP     │                   ║
║  │                    │       │                    │                   ║
║  │  Solve dual:      │       │  φ(x) → Dense(64)  │                   ║
║  │  (K_tree + αI)β=y │       │       → BatchNorm   │                   ║
║  │                    │       │       → ReLU        │                   ║
║  │  V = β  ∈ ℝ^N     │       │       → Dropout(0.1)│                   ║
║  │                    │       │       → Dense(32)   │                   ║
║  │  (N = training     │       │       → BatchNorm   │                   ║
║  │   sample count)    │       │       → ReLU        │                   ║
║  │                    │       │       → Dropout(0.1)│                   ║
║  │  O(N³) or O(N·L²) │       │       → Dense(1)    │                   ║
║  └────────────────────┘       │                    │                   ║
║                               │  V = MLP(φ(x))     │                   ║
║                               └────────────────────┘                   ║
╚══════════════════════════════════════════════════════════════════════════╝
                                  │
                                  ▼
┌══════════════════════════════════════════════════════════════════════════┐
║  PHASE 3 — ZERO-TEMPERATURE ATTENTION AGGREGATION                      ║
║                                                                         ║
║  ┌──────────────────────────────────────────────────────────────┐      ║
║  │                                                              │      ║
║  │   ŷ(x) = Σᵢ K_tree(x, xᵢ) · V(xᵢ) / Σⱼ K_tree(x, xⱼ)      │      ║
║  │         = Q(x) · K(X_train)^T · V / sum(Q(x) · K(X_train)^T)│      ║
║  │                                                              │      ║
║  │   where:                                                     │      ║
║  │     Q(x) = φ(x)  ∈ {0,1}^L          (one-hot query vector)  │      ║
║  │     K    = φ(X_train) ∈ {0,1}^{N×L} (key matrix)            │      ║
║  │     V    = β  ∈ ℝ^N  or  MLP(φ(x))                          │      ║
║  │                                                              │      ║
║  └──────────────────────────────────────────────────────────────┘      ║
║                                                                         ║
║  This is mathematically equivalent to Transformer attention:           ║
║    Attention(Q,K,V) = softmax(QK^T/√d)V                                ║
║  with:                                                                 ║
║    • softmax → hard tree-routing (T→0 limit)                           ║
║    • Q/K   → one-hot leaf membership (learned by GBDT)                 ║
║    • V     → learned via KRR or MLP refit                              ║
║    • Nonlinearity → front-loaded in tree splits (not in softmax)       ║
╚══════════════════════════════════════════════════════════════════════════╝
```

| Property | Value |
|---|---|
| Parameter count (default, KRR path) | GBDT: O(T · num_leaves) leaf scores (discarded); KRR: O(N) dual coefficients |
| Parameter count (default, MLP path) | GBDT: O(T · num_leaves) leaf scores (discarded); MLP: ~400k params for [64,32] hidden, L=6200 input |
| Time complexity (train) | O(N·T·d·depth + N³) for KRR; O(N·T·d·depth + N·L·epochs) for MLP |
| Time complexity (inference) | O(T·(N+M)) for efficient KRR; O(M·L) for MLP |
| Space complexity | O(N²) for KRR kernel matrix; O(N·L + ΣHᵢ) for MLP |
| Hardware requirements | CPU (scikit-learn, LightGBM); optional GPU for MLP value head |

## 3. The core components

### 3.1 Phase 1 — Geometry (Q & K): TreeKernelGeometry

**Intuition.**

A GBDT ensemble partitions the input space into T axis-aligned rectangles (one per tree). Each sample falls into exactly one leaf per tree, giving a T-length vector of leaf indices. This hard routing is the model's QUERY and KEY: two samples are "similar" under the GBDT geometry when they co-occur in the same leaf across many trees. The fraction of shared leaf assignments across the ensemble is the *tree kernel* (Breiman, 2001), a valid positive-definite kernel grounded in the Random Forest proximity measure.

**Equations.**

Let the GBDT ensemble consist of T trees. For a sample x, define:

```
leaf_t(x)  ∈ {0, ..., num_leaves_t - 1}    (leaf index in tree t)
φ(x)       ∈ {0,1}^L,  L = Σ_t num_leaves_t   (one-hot encoding)
φ(x)[offset_t + leaf_t(x)] = 1 for each t     (exactly one 1 per tree block)
```

The tree kernel between samples x and x' is:

```
K_tree(x, x') = (1/T) · Σ_t 𝟙[leaf_t(x) == leaf_t(x')]
              = (1/T) · φ(x) · φ(x')^T
```

In QKV language:

```
Q(x)   = φ(x)           ∈ ℝ^{1×L}   (query vector for test sample)
K      = φ(X_train)     ∈ ℝ^{N×L}   (key matrix for training set)
Q·K^T  = φ(x)·φ(X_train)^T          (co-occurrence counts per training sample)
```

**Key properties:**
- K_tree ∈ [0,1]; diagonal entries are 1.0 (self-similarity)
- The kernel matrix is positive semidefinite (verified numerically — all eigenvalues ≥ -1e-10)
- With T < 20 trees, K_tree takes only (T+1) discrete values — potentially too coarse for effective KRR

### 3.2 Phase 2 — Values (V): KRRValueHead and MLPValueHead

**Intuition.**

After freezing the GBDT geometry, we discard its default leaf scores and learn new VALUE representations. Two options:

**Option A — KRR (Kernel Ridge Regression).** The tree kernel defines an RKHS. By the representer theorem, the optimal regularized predictor in this RKHS is a linear combination of kernel evaluations at training points: `ŷ(x) = Σ_i β_i · K_tree(x, x_i)`. The dual coefficients β are learned by solving `(K_tree + αI)β = y`. These β coefficients ARE the V values — each training sample gets a scalar value coefficient, and prediction is attention aggregation: `ŷ_test = K_test @ β = Q_test · K^T · V`.

**Option B — MLP (Multi-Layer Perceptron).** If tree leaves contain heterogeneous targets (high within-leaf variance), the piecewise-constant tree kernel RKHS may be too rigid. A small MLP on the sparse one-hot features `φ(x)` can learn non-linear V functions that capture intra-leaf structure. The architecture is `φ(x) → Linear(64) → BatchNorm → ReLU → Dropout(0.1) → Linear(32) → BatchNorm → ReLU → Dropout(0.1) → Linear(1)`, trained with AdamW, cosine LR schedule, and early stopping.

**Equations.**

KRR value head:
```
(K_tree + αI) β = y          →  β = (K_tree + αI)^{-1} y

ŷ_test = K_test @ β          →  (M,) prediction
       = K_test · V           →  V = β, the dual coefficients
```

MLP value head:
```
V(φ(x)) = W₃ · σ(W₂ · σ(W₁ · φ(x) + b₁) + b₂) + b₃

ŷ_test = V(φ(X_test))        →  direct V prediction (no attention)
```

### 3.3 Phase 3 — Zero-Temperature Attention Aggregation

**Intuition.**

The final prediction is the Nadaraya-Watson estimator with the tree kernel as the similarity and the learned V as the value function. For KRR, this is mathematically identical to the Q·K·V formulation — the dual coefficients β from the KRR solve are the V, and the tree kernel is the Q·K dot product. No softmax is applied because the tree routing is already hard (each sample reaches exactly one leaf per tree), so the temperature is effectively zero.

**Equations.**

```
ŷ(x) = Σ_i K_tree(x, x_i) · V_i / Σ_j K_tree(x, x_j)
     = Q(x) · K(X_train)^T · V  /  sum(Q(x) · K(X_train)^T)
```

For the **KRR path** (attention aggregation):

```python
# Phase 1: GBDT geometry
geo = TreeKernelGeometry(engine="lightgbm", params=gbdt_params)
geo.fit(X_train, y_train)

# Phase 2: KRR value head → β = V
K_train = geo.compute_tree_kernel(geo.train_leaves_, geo.train_leaves_)
krr = KernelRidge(alpha=1.0, kernel="precomputed")
krr.fit(K_train, y_train)
V = krr.dual_coef_.ravel()          # (N,) — the VALUES

# Phase 3: Attention aggregation → ŷ_test = Q · K^T · V
test_leaves = geo.predict_leaves(X_test)
K_test = geo.compute_tree_kernel(test_leaves, geo.train_leaves_)
y_pred = K_test @ V                 # (M,) — attention-weighted prediction
```

Shape at each step for default config (N=1000, T=200, L=6200, M=200):

| Stage | Shape | Notes |
|---|---|---|
| Input X_train | (1000, D) | D = n_features |
| Input y_train | (1000,) | float64 |
| leaf_idx_train | (1000, 200) | per-tree leaf assignments |
| one-hot φ(X_train) | (1000, 6200) | sparse with 200 non-zeros per row |
| K_train | (1000, 1000) | tree kernel, diagonal = 1.0 |
| V = β | (1000,) | KRR dual coefficients |
| φ(X_test) | (200, 6200) | sparse one-hot |
| K_test | (200, 1000) | attention weights in [0, 1] |
| y_pred | (200,) | final prediction |

## 4. Design decisions

| Decision | Alternative considered | Why we chose this | Trade-off accepted |
|---|---|---|---|
| **GBDT for Q/K** (geometry.py) | Learned neural embeddings, random projections | Tree ensembles produce hard, interpretable, task-adaptive partitions; axis-aligned splits are data-efficient for tabular data | Discrete partition is not differentiable; cannot be fine-tuned after Phase 1 |
| **One-hot leaf encoding** (leaves_to_onehot) | Soft assignment, leaf-index-as-feature | Exactly T ones per row gives clean proximity kernel; sparse storage (CSR) keeps memory manageable | Dense conversion for MLP can be large (N × L) |
| **Freeze geometry, refit V** (value_heads.py) | End-to-end fine-tuning | Decoupling lets V be simpler (KRR closed-form, or small MLP) and better regularized | Misses potential synergy of joint optimization |
| **KRR value head** (KRRValueHead) | Linear regression, RF, full GP | Closed-form solution with single hyperparameter (α); representer theorem guarantees optimality in tree-kernel RKHS | O(N³) solve limits to N < 10000; requires precomputed kernel matrix |
| **MLP value head** (MLPValueHead) | Deeper network, no dropout | Captures non-linear intra-leaf structure; BatchNorm + Dropout + early stopping controls overfitting on sparse features | More hyperparameters; slower to train; no closed-form solution |
| **Zero-temperature (no softmax)** (model.py predict) | Softmax with learnable temperature | Tree routing is already hard (one-hot per tree); softmax on [0,1]-valued kernel blur would diffuse attention signal | No gradient signal for routing; cannot learn "softer" similarities |
| **Per-tree efficient inference** (model.py _compute_efficient_kernel) | Full dense kernel O(M·N) | Reverse leaf index gives O(T·avg_leaf_size) per query — exact, not approximate | Index memory O(N·T); requires one pass per tree |
| **Architecture diagnostics** (diagnostics.py) | Manual KRR/MLP selection | Automated r2_leaf_mean rule provides data-driven value-head selection without grid search | Only valid for regression; threshold values (0.85, 0.6) are heuristic |

## 5. Domain-specific considerations (Tabular ML)

| Concern | GNW-Attention answer |
|---|---|
| **Sparse high-dimensional leaf features** | φ(x) is one-hot with dimension L = Σ num_leaves_t (up to thousands). Exactly T entries are non-zero. Use CSR for storage, dense only for MLP mini-batches. |
| **Categorical feature handling** | GBDT natively handles categoricals; leaf embedding inherits this. No special encoding needed. |
| **Missing values** | LightGBM handles NaN by default routing; leaf assignments work as usual. |
| **Feature importance** | Available from GBDT (gain-based, permutation). Tree-kernel attention gives instance-level importance via attention weights. |
| **Scale sensitivity** | GBDT is scale-invariant (split-based). KRR on precomputed tree kernel needs no scaling. MLP on binary leaf features needs no scaling. |
| **Out-of-distribution detection** | Test samples routing to unseen leaf combinations get K_tree(x, train) = 0 for many training samples; attention entropy drops — a natural OOD signal. |
| **Interpretability** | Attention weights A[i,j] = K_tree(x_i, x_j) provide instance-level explanations: "which training samples are most similar under the tree partition." |

**Comparison to standard Transformer attention:**

| Aspect | Standard Transformer | GNW-Attention |
|---|---|---|
| Q, K | Learned projections of tokens | Hard one-hot leaf assignments from GBDT |
| V | Learned linear projection of tokens | KRR dual coefficients β or MLP output |
| Q·K^T | Dot product in ℝ^d | One-hot dot product → co-occurring leaf count |
| Normalization | softmax(· / √d) | Hard routing (T→0), no normalization needed |
| Nonlinearity | Back-loaded in softmax | Front-loaded in tree routing |
| Causality | Masked attention for autoregressive | No causality (tabular setting) |
| Multihead | Multiple independent QKV projections | Each tree is effectively a "head" |
| Context window | Fixed max_seq_len | Always all N training samples (via per-tree aggregation) |
| Complexity | O(N²) for pairwise attention | O(T·N) for kernel + O(T·M) for inference |

## 6. Known limitations

- **Primary hypothesis unverified** — The main claim (GNW-attention outperforms raw GBDT + plain KRR on N > 5000) has not been tested on real-world datasets. All current results are on synthetic data. See [BENCHMARKS.md](BENCHMARKS.md#research-quality-evaluation) for blocking gaps.
- **O(N³) KRR solve** — The tree kernel matrix is size N×N. Full solve becomes prohibitive above N ~ 10,000. Mitigation: use MLP value head (mini-batch training, no kernel matrix) or Nyström approximation.
- **No classification support** — Current implementation is regression-only. Classification would require a softmax output layer and cross-entropy loss.
- **Front-loaded nonlinearity vs. softmax untested** — The claim that zero-temperature (hard routing) is beneficial compared to softmax attention on tree kernels remains a hypothesis with no empirical comparison. `TODO: unverified`
- **No real-world benchmarks** — All validation is on synthetic data generators (`make_smooth_regression`, `make_step_regression`, `make_interaction_regression`, `make_mixed_regression`). Real-world UCI/OpenML benchmarks needed.
- **No statistical significance testing** — The research contract requires paired t-test across 5+ folds; not yet implemented.
- **MLP overfitting risk** — Some leaf assignments may occur only once in training, especially with deep trees. MLP dropout + early stopping mitigate but do not eliminate this risk.
- **Tree kernel degeneracy with few trees** — With T < 20 trees, the kernel takes only (T+1) discrete values. Recommended: T ≥ 50 for KRR, or use MLP value head.
- **Attention weight interpretability unvalidated** — The claim that tree-kernel attention provides instance-level interpretability has no qualitative analysis. `TODO: unverified`
