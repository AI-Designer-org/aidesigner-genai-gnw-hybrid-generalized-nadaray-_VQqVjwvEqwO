# API Reference

## `gnw_hybrid.config`

### `class GNWModelConfig`
Configuration for the GNW-Hybrid model. Controls all three pipeline phases.

**Fields:**

| Field | Type | Default | Rationale |
|---|---|---|---|
| `task` | str | `"regression"` | Task type. `"regression"` or `"classification"`. |
| `n_classes` | int | 1 | Number of classes for classification. |
| `gbdt_n_estimators` | int | 200 | Number of trees in GBDT ensemble. More trees → smoother kernel. |
| `gbdt_num_leaves` | int | 31 | Max leaves per tree. Controls partition granularity. |
| `gbdt_max_depth` | int | -1 | Max tree depth (-1 = unlimited, bounded by num_leaves). |
| `gbdt_learning_rate` | float | 0.1 | GBDT shrinkage. |
| `gbdt_min_child_samples` | int | 20 | Min samples per leaf. Prevents singleton leaves. |
| `gbdt_subsample` | float | 0.8 | Row subsampling ratio. |
| `gbdt_colsample_bytree` | float | 0.8 | Feature subsampling per tree. |
| `gbdt_reg_alpha` | float | 0.0 | L1 regularization on leaf scores. |
| `gbdt_reg_lambda` | float | 1.0 | L2 regularization on leaf scores. |
| `gbdt_boosting_type` | str | `"gbdt"` | LightGBM boosting type: `"gbdt"`, `"dart"`, `"goss"`. |
| `gbdt_random_state` | int | 42 | Random seed for GBDT. |
| `gbdt_early_stopping_rounds` | int | 0 | Early stopping rounds (0 = disabled). |
| `leaf_representation` | str | `"onehot"` | Leaf encoding: `"onehot"` or `"leaf_idx"`. |
| `value_head` | str | `"krr"` | Value head type: `"krr"`, `"mlp"`, `"linear"`, `"identity"`. |
| `krr_alpha` | float | 1.0 | Ridge regularization for KRR. |
| `krr_kernel` | str | `"precomputed"` | Kernel type for KRR. Use `"precomputed"` for tree kernel. |
| `mlp_hidden_dims` | List[int] | `[64, 32]` | Hidden layer sizes for MLP value head. |
| `mlp_activation` | str | `"relu"` | Activation: `"relu"`, `"gelu"`, `"tanh"`. |
| `mlp_learning_rate` | float | 0.001 | AdamW learning rate for MLP. |
| `mlp_epochs` | int | 200 | Max training epochs for MLP. |
| `mlp_batch_size` | int | 64 | Minibatch size for MLP. |
| `mlp_weight_decay` | float | 0.0001 | AdamW weight decay. |
| `mlp_validation_split` | float | 0.1 | Validation fraction for early stopping. |
| `mlp_patience` | int | 20 | Early stopping patience. |
| `mlp_dropout` | float | 0.1 | Dropout rate between hidden layers. |
| `mlp_optimizer` | str | `"adamw"` | Optimizer: `"adamw"`, `"adam"`, `"sgd"`. |
| `mlp_lr_scheduler` | str | `"cosine"` | LR scheduler: `"cosine"`, `"plateau"`, `"none"`. |
| `mlp_grad_clip_norm` | float | 1.0 | Gradient clipping max norm. |
| `temperature` | float | 0.0 | Attention temperature. 0.0 = hard routing (no softmax). |
| `normalize_kernel` | bool | True | Divide tree kernel by n_trees. |
| `attention_normalization` | str | `"kernel"` | Normalization: `"kernel"` (NW-style) or `"softmax"` (if temp > 0). |
| `device` | str | `"cpu"` | Device: `"cpu"` or `"cuda"`. |
| `dtype` | str | `"float64"` | Precision for KRR solve. |

---

## `gnw_hybrid.geometry`

### `class TreeKernelGeometry`
Train a GBDT ensemble and extract the tree kernel geometry (Q/K space).

**Constructor:**
```python
TreeKernelGeometry(
    engine: str = "lightgbm",
    params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
)
```

**Methods:**

- `fit(X, y, eval_set=None)` — Train GBDT and extract leaf geometry.
  - `X`: (N, D) training features
  - `y`: (N,) training targets
  - Returns: self

- `predict_leaves(X)` — Return leaf indices for each sample in each tree.
  - `X`: (M, D) input features
  - Returns: (M, T) leaf indices, dtype int

- `leaves_to_onehot(leaf_indices)` — Convert leaf indices to dense one-hot matrix.
  - `leaf_indices`: (N, T) from `predict_leaves`
  - Returns: (N, L) float32 array, exactly T non-zeros per row

- `leaves_to_sparse_onehot(leaf_indices)` — Convert to sparse CSR one-hot matrix.
  - `leaf_indices`: (N, T)
  - Returns: csr_matrix (N, L), float32

- `compute_tree_kernel(leaf_idx_a, leaf_idx_b)` — Compute tree kernel between two sets.
  - `K(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]`
  - Returns: (n_a, n_b) float64, values in [0, 1]

- `predict(X)` — Raw GBDT predictions (baseline).
  - Returns: (N,) float64

- `get_feature_importance(importance_type="gain")` — GBDT feature importances.
  - Returns: (n_features,) array of non-negative values

---

## `gnw_hybrid.value_heads`

### `class AbstractValueHead(ABC, nn.Module)`
Base class for value heads. Subclasses must implement `forward()`.

**Methods:**
- `forward(x)` — `x`: (B, input_dim) → (B, 1). Abstract.
- `fit(X, y, X_val=None, y_val=None)` — Fit value head. Abstract.
- `predict(X)` — NumPy interface. `X`: (N, input_dim) → (N,).

### `class KRRValueHead`
Kernel Ridge Regression value head. Learns V via closed-form KRR.

**Constructor:**
```python
KRRValueHead(alpha: float = 1.0, kernel: str = "precomputed")
```

**Methods:**
- `fit(X, y, kernel_matrix=None)` — Fit KRR on precomputed tree kernel.
  - `kernel_matrix`: (N, N) from `compute_tree_kernel`
  - Stores `dual_coef_`: (N,) — these are the V values.

- `predict(X)` — Predict from leaf features.
  - Returns: (N,)

- `predict_with_kernel(kernel_matrix)` — Attention aggregation: `ŷ = K_test @ β`.
  - `kernel_matrix`: (M, N) test-vs-train kernel
  - Returns: (M,) — Q·K·V attention prediction

### `class MLPValueHead(AbstractValueHead)`
Small neural network value head with AdamW optimization.

**Constructor:**
```python
MLPValueHead(
    input_dim: int,
    hidden_dims: Optional[List[int]] = None,
    activation: str = "relu",
    learning_rate: float = 1e-3,
    epochs: int = 200,
    batch_size: int = 256,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    use_batch_norm: bool = True,
    patience: int = 20,
    lr_scheduler: str = "cosine",
    grad_clip_norm: float = 1.0,
    device: str = "cpu",
    verbose: bool = False,
    random_state: int = 42,
)
```

**Methods:**
- `forward(x)` — `x`: (B, input_dim) → (B, 1). Casts to float32 for bf16/fp16 safety.
- `fit(X, y, X_val=None, y_val=None)` — Train with AdamW, early stopping, cosine LR.
- `predict(X)` — `X`: (N, input_dim) → (N,)
- `save(path)` — Save model weights.
- `load(path)` — Load model weights.

### `class IdentityValueHead`
Dummy value head returning raw training labels. Classical NW estimator with tree kernel.

**Methods:**
- `fit(X, y)` — Store training targets as V.
- `predict(X)` — Return stored labels.

### `class LinearValueHead`
Ridge regression on one-hot leaf features. Middle ground between KRR and MLP.

**Constructor:**
```python
LinearValueHead(alpha: float = 1.0)
```

**Methods:**
- `fit(X, y)` — Fit Ridge regression.
- `predict(X)` — Predict from leaf features.

---

## `gnw_hybrid.model`

### `class GNWHybridRegressor(BaseEstimator, RegressorMixin)`
Generalized Nadaraya-Watson Hybrid Regressor. The full three-phase pipeline.

**Constructor:**
```python
GNWHybridRegressor(
    config: Optional[GNWModelConfig] = None,
    gbdt_engine: str = "lightgbm",
    gbdt_params: Optional[Dict[str, Any]] = None,
    value_head_type: str = "krr",
    value_head_params: Optional[Dict[str, Any]] = None,
    attention_mode: str = "efficient",
    normalize_attention: bool = True,
    min_cooccurrence: int = 1,
    random_state: int = 42,
    verbose: bool = False,
)
```

**Methods:**

- `fit(X, y, X_val=None, y_val=None)` — Run the full three-phase training pipeline.
  - Phase 1: Train GBDT → extract leaf indices (Q/K space)
  - Phase 2: Fit value head on frozen leaf features (V space)
  - Phase 3: Ready attention aggregation for predict time
  - `X`: (N, D), `y`: (N,)
  - Returns: self

- `predict(X)` — Predict using attention-weighted aggregation.
  - For KRR V: `ŷ = K_test @ β` (attention aggregation, NW-style normalized)
  - For MLP V: `ŷ = MLP(φ(x))` (direct V prediction)
  - `X`: (M, D) → Returns: (M,)

- `predict_with_attention(X)` — Explicit attention aggregation for all value head types.
  - `ŷ(x) = Σ K_tree(x, x_i) · V_i / Σ K_tree(x, x_i)`
  - `X`: (M, D) → Returns: (M,)

- `predict_raw_gbdt(X)` — Raw GBDT predictions (baseline, no refit).
  - `X`: (M, D) → Returns: (M,)

- `predict_direct_v(X)` — Value head only, no attention aggregation (ablation).
  - `X`: (M, D) → Returns: (M,)

- `get_attention_stats(X)` — Attention weight distribution statistics.
  - Returns dict with keys: `mean_nonzero_weights`, `std_nonzero_weights`, `min_nonzero`, `max_nonzero`, `mean_weight_sum`, `pct_dense`, `n_test`, `n_train`

- `get_feature_importance()` — GBDT feature importances.
  - Returns: (n_features,) array

**Stored attributes (after fit):**
- `geometry_`: `TreeKernelGeometry` instance
- `value_head_`: Trained value head (KRRValueHead, MLPValueHead, etc.)
- `train_leaves_`: (N, T) training leaf indices
- `train_values_`: (N,) computed V values for training samples
- `n_trees_`: int, number of trees
- `n_leaves_per_tree_`: (T,) leaves per tree
- `total_leaves_`: int, sum of all leaves
- `leaf_index_`: Dict[int, Dict[int, np.ndarray]] — reverse index for efficient attention
- `fit_time_`: float, total fit time in seconds

---

## `gnw_hybrid.diagnostics`

### `region_bias_diagnostic(leaf_idx, y)`
Analyze within-leaf target variance to assess geometry quality.

- `leaf_idx`: (N, T) — leaf indices
- `y`: (N,) — targets
- Returns dict: `mean_within_leaf_var`, `total_var`, `r2_leaf_mean`, `n_leaves_analyzed`, `n_empty_leaves`

### `architecture_diagnostics(X, y, n_estimators=50, num_leaves=15, max_depth=4, random_state=42)`
Pre-flight check to recommend KRR vs. MLP value head.

- Decision rule: r2_leaf_mean > 0.85 → KRR; r2_leaf_mean < 0.60 → MLP; else → tie
- Returns dict: `recommended_value_head`, `r2_leaf_mean`, `mean_within_leaf_var`, `note`

---

## `gnw_hybrid.baselines`

### `train_gbdt_baseline(X_train, y_train, params=None, X_val=None, y_val=None)`
Returns a `predict(X_test) → ndarray` function for raw GBDT.

### `train_krr_baseline(X_train, y_train, alpha=1.0, kernel="rbf", gamma=None)`
Returns predict function for KRR on raw features (no tree embedding).

### `train_mlp_baseline(X_train, y_train, hidden_dims=[64,32], ...)`
Returns predict function for MLP on raw features (no tree embedding).

### `train_direct_v_baseline(X_train, y_train, geometry_params=None, value_head_type="krr", ...)`
Returns predict function for V-only (no attention aggregation). Key ablation.

---

## `gnw_hybrid.utils`

### `regression_metrics(y_true, y_pred)`
Returns dict with `rmse`, `mae`, `r2`.

### `classification_metrics(y_true, y_pred, y_proba=None)`
Returns dict with `accuracy`, `f1`, and optionally `auc_roc`.

### `train_val_test_split(X, y, val_size=0.15, test_size=0.15, random_state=42)`
Returns `X_train, X_val, X_test, y_train, y_val, y_test`.

### `make_smooth_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)`
Linear target: `y = X[:5] @ w + noise`.

### `make_step_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)`
Piecewise constant: `y = I(x1>0) + I(x2>0.5) + noise`.

### `make_interaction_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)`
Multiplicative interactions: `y = x1·x2 + sin(x3) + exp(-x4²) + noise`.

### `make_mixed_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)`
Smooth + step: `y = sin(x1) + I(x2>0) + x3² + noise`.

### `class ResultsTracker`
Track experiment results across models and datasets.
- `add(model_name, dataset, metrics, params=None)` — Record an entry.
- `to_dataframe()` → pandas DataFrame
- `summary()` → formatted string
- `save(path)` → CSV export

### `count_params(model)`
Print total and trainable parameter counts for a torch.nn.Module.
