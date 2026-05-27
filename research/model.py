"""
model.py  —  GNW Hybrid Model Implementation
==============================================

Generalized Nadaraya–Watson operator with explicit
  Geometry (Q, K) ← GBDT leaf routing
  Values (V)     ← KRR or MLP refit

Implements the **zero-temperature Q·K·V attention mechanism**
where the non-linearity is entirely front-loaded in the tree's hard
routing rather than back-loaded in a softmax network.

Architecture
────────────
Phase 1  —  Geometry learning  (GBDT)
    Train a gradient-boosted decision tree ensemble on (X, y).
    Extract hard, one-hot leaf-membership vectors for every sample.
    These serve as the **queries (Q)** and **keys (K)**.

Phase 2  —  Value learning  (refit)
    Discard the default scalar leaf scores of the GBDT.
    Fit a value head V(leaf_features) on the extracted leaf features.
    Two variants:
      • KRR :  kernel ridge regression on the tree kernel
      • MLP :  small neural network on the one-hot leaf features

Phase 3  —  Prediction  (zero-temperature attention)
    ŷ(x) = Q · K^T · V    where
      Q = φ(x_test)  ∈ {0,1}^L        (one-hot leaf embedding)
      K = φ(X_train) ∈ {0,1}^{N×L}    (all training leaf embeddings)
      V ∈ ℝ^N                          (learned value representations)

    This is mathematically equivalent to Transformer attention with the
    softmax replaced by the tree's hard-routing operator (T → 0 limit).

References
──────────
  • Nadaraya (1964)  —  On estimating regression
  • Watson (1965)    —  Smooth regression analysis
  • Breiman (2001)   —  Random Forests (proximity matrix)
  • Friedman (2001)  —  Greedy function approximation (GBDT)
  • Vaswani et al. (2017)  —  Attention Is All You Need (Q·K·V)
  • Murphy (2022)    —  Probabilistic ML, §18.7 (GNW operator)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple, Union

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.sparse import csr_matrix
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


# ═══════════════════════════════════════════════════════════
#  Phase 1 — Geometry Extractor  (GBDT → Q & K)
# ═══════════════════════════════════════════════════════════

class TreeKernelGeometry:
    """Learned sparse partition geometry via GBDT.

    Trains a GBDT ensemble to learn task-adaptive decision boundaries.
    Each sample is routed by each tree to exactly one leaf — this hard,
    one-hot assignment is the **query/key representation** φ(x).

    The tree kernel K(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]
    measures proximity in the learned partition and is used as the
    attention similarity in the Q·K·V aggregation.

    Attributes
    ----------
    model_ : lightgbm.LGBMRegressor
        Trained GBDT model.
    leaf_indices_train_ : np.ndarray, shape (n_train, n_trees)
        Leaf index per tree for each training sample.
    n_trees_ : int
        Number of trees in the ensemble.
    n_leaves_per_tree_ : np.ndarray
        Number of leaves in each tree.
    total_leaves_ : int
        Sum of n_leaves_per_tree_ — dimensionality of φ(x).
    is_fitted_ : bool
    """

    def __init__(self, gbdt_params: Optional[Dict] = None):
        self.gbdt_params = gbdt_params or {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> TreeKernelGeometry:
        """Train the GBDT and store leaf assignments as the geometry.

        Parameters
        ----------
        X : ndarray, shape (n_samples, n_features)
        y : ndarray, shape (n_samples,)

        Returns
        -------
        self
        """
        params = dict(
            boosting_type="gbdt",
            num_leaves=31,
            n_estimators=200,
            learning_rate=0.1,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.0,
            reg_lambda=1.0,
            verbosity=-1,
        )
        params.update(self.gbdt_params)

        self.model_ = lgb.LGBMRegressor(**params)
        self.model_.fit(X, y)

        # Extract leaf indices — the hard routing decisions
        leaf_indices = self.model_.predict(X, pred_leaf=True)
        self.leaf_indices_train_ = np.asarray(leaf_indices, dtype=np.int32)
        self.n_trees_ = self.leaf_indices_train_.shape[1]

        # Count leaves per tree from model structure
        booster = self.model_.booster_
        tree_info = booster.dump_model()["tree_info"]
        self.n_leaves_per_tree_ = np.array(
            [t["num_leaves"] for t in tree_info],
            dtype=np.int32,
        )
        self.total_leaves_ = int(self.n_leaves_per_tree_.sum())
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract leaf indices (raw routing) for new data.

        Returns
        -------
        leaf_idx : ndarray, shape (n_samples, n_trees)
        """
        assert self.is_fitted_, "Call fit() first."
        leaf_idx = self.model_.predict(X, pred_leaf=True)
        return np.asarray(leaf_idx, dtype=np.int32)

    def to_onehot(self, leaf_idx: np.ndarray) -> csr_matrix:
        """Convert leaf indices to sparse one-hot matrix φ(X).

        Each tree contributes a block of columns; within each block
        exactly one column is 1.0 per sample (hard routing).

        Parameters
        ----------
        leaf_idx : ndarray, shape (n, n_trees)

        Returns
        -------
        csr_matrix, shape (n, total_leaves_)
        """
        n, T = leaf_idx.shape
        # Offsets: start column for each tree's leaf block
        offsets = np.insert(np.cumsum(self.n_leaves_per_tree_), 0, 0)[:-1]
        cols = leaf_idx + offsets[None, :]  # (n, T)
        rows = np.repeat(np.arange(n), T)
        data = np.ones(n * T, dtype=np.float64)
        return csr_matrix(
            (data, (rows, cols.ravel())),
            shape=(n, self.total_leaves_),
        )

    def tree_kernel(
        self, leaf_idx_a: np.ndarray, leaf_idx_b: np.ndarray
    ) -> np.ndarray:
        """Compute the tree kernel: fraction of shared leaf assignments.

        K(x, x') = (1/T) Σ_t 𝟙[leaf_t(x) == leaf_t(x')]

        This is the **attention similarity** in the Q·K·V formulation:
            Q · K^T = φ(x_test) · φ(X_train)^T  =  T * K(x_test, X_train)

        Parameters
        ----------
        leaf_idx_a : ndarray, shape (n_a, n_trees)
        leaf_idx_b : ndarray, shape (n_b, n_trees)

        Returns
        -------
        K : ndarray, shape (n_a, n_b)
        """
        K = np.zeros((leaf_idx_a.shape[0], leaf_idx_b.shape[0]), dtype=np.float64)
        for t in range(self.n_trees_):
            K += leaf_idx_a[:, [t]] == leaf_idx_b[:, t][None, :]
        return K / self.n_trees_

    def tree_kernel_precomputed(
        self, leaf_idx: np.ndarray
    ) -> np.ndarray:
        """K(x, X_train) — shortcut for predict-time use."""
        return self.tree_kernel(leaf_idx, self.leaf_indices_train_)


# ═══════════════════════════════════════════════════════════
#  Phase 2a — KRR Value Head
# ═══════════════════════════════════════════════════════════

class KRRValueHead:
    """Kernel ridge regression refit on the tree kernel.

    Solves  (K_tree + αI) β = y_train  where K_tree is the N×N tree
    kernel of the training set.  The dual coefficients β become the
    **value representations** V in the attention framework.

    The prediction for a test point x is:

        ŷ(x) = Σ_i β_i · K_tree(x, x_i)
             = φ(x) · Φ(X_train)^T · β
             = Q · K^T · V                     [zero-temperature attention]

    where:
        Q = φ(x) ∈ {0,1}^L          (one-hot query)
        K = φ(X_train) ∈ {0,1}^{N×L}  (one-hot keys)
        V = β ∈ ℝ^N                  (value coefficients)
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.beta_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None

    def fit(
        self, geometry: TreeKernelGeometry, y_train: np.ndarray
    ) -> KRRValueHead:
        """Fit KRR on the tree kernel.

        Solves the linear system (K_tree + αI) β = y, which is the
        standard KRR dual solution using the precomputed tree kernel.

        Efficient O(n^3) solve for n training samples. For large n,
        use iterative solvers or the Nyström approximation.

        Parameters
        ----------
        geometry : TreeKernelGeometry
            Fitted geometry with training leaf indices available.
        y_train : ndarray, shape (n_train,)
            Original training targets.
        """
        K_train = geometry.tree_kernel(
            geometry.leaf_indices_train_, geometry.leaf_indices_train_
        )
        n = K_train.shape[0]
        A = K_train + self.alpha * np.eye(n)
        self.beta_ = np.linalg.solve(A, y_train)
        self.y_train_ = y_train.copy()
        return self

    def predict(
        self, geometry: TreeKernelGeometry, X_test: np.ndarray
    ) -> np.ndarray:
        """Predict via KRR on the tree kernel (zero-temperature Q·K·V).

        Efficient O(n_trees × (n_train + n_test)) implementation using
        per-leaf beta sums rather than O(n_test × n_train) dot products.

        Parameters
        ----------
        geometry : TreeKernelGeometry
        X_test : ndarray, shape (n_test, n_features)

        Returns
        -------
        y_pred : ndarray, shape (n_test,)
        """
        leaf_test = geometry.transform(X_test)          # (m, T)
        leaf_train = geometry.leaf_indices_train_        # (n, T)
        m, T = leaf_test.shape
        pred = np.zeros(m, dtype=np.float64)

        for t in range(T):
            n_leaves_t = int(geometry.n_leaves_per_tree_[t])
            leaf_sums = np.zeros(n_leaves_t, dtype=np.float64)
            # Sum β for training samples in each leaf of tree t
            np.add.at(leaf_sums, leaf_train[:, t], self.beta_)
            pred += leaf_sums[leaf_test[:, t]]

        return pred / T

    def predict_attention(
        self,
        geometry: TreeKernelGeometry,
        X_test: np.ndarray,
        temperature: float = 0.0,
    ) -> np.ndarray:
        """Explicit Q·K·V attention formulation.

        The tree kernel provides the attention logits via dot-product
        similarity of leaf-membership vectors:

            logits(x, x_i) = K_tree(x, x_i)    [tree kernel similarity]

        With *zero temperature* (hard routing, T=0):
            There is no softmax — the routing itself is already hard.
            The "attention" is the raw tree kernel dot product:
                ŷ(x) = Σ_i K_tree(x, x_i) · β_i
                     = Q · K^T · V

        With *temperature > 0* (experimental):
            Applies softmax(K_tree / T) to produce a softer attention
            distribution over training samples.

        Parameters
        ----------
        geometry : TreeKernelGeometry
        X_test : ndarray, shape (n_test, n_features)
        temperature : float
            0.0 = zero-temperature (hard tree routing, no softmax).
            >0  = experimental softmax temperature.

        Returns
        -------
        y_pred : ndarray, shape (n_test,)
        """
        leaf_test = geometry.transform(X_test)
        leaf_train = geometry.leaf_indices_train_

        # Compute K_test: tree kernel between test and train
        # φ(x_test) · φ(X_train)^T  counts co-occurring leaves per tree
        onehot_test = geometry.to_onehot(leaf_test)
        onehot_train = geometry.to_onehot(leaf_train)
        K_test = (onehot_test @ onehot_train.T).toarray()  # (m, n)
        # Normalize by tree count
        K_test = K_test / geometry.n_trees_

        if temperature > 0.0:
            # Softmax attention (diagnostic / experimental)
            logits = K_test / temperature
            logits -= logits.max(axis=1, keepdims=True)  # numerical stability
            weights = np.exp(logits)
            weights /= weights.sum(axis=1, keepdims=True) + 1e-15
            return weights @ self.beta_

        # Zero-temperature: direct Q·K·V
        return K_test @ self.beta_


# ═══════════════════════════════════════════════════════════
#  Phase 2b — MLP Value Head
# ═══════════════════════════════════════════════════════════

class MLPValueHead(nn.Module):
    """Small neural network on the one-hot leaf features φ(x).

    Architecture:  φ(x) → Dense(d_1) → Act → Dropout → Dense(d_2) → Act
                   → Dropout → Dense(1)

    Learns a non-linear mapping from leaf-membership features to
    target values, capturing intra-leaf dynamics that the linear
    tree-kernel KRR may miss.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = (64, 32),
        activation: str = "relu",
    ):
        super().__init__()
        self.input_dim = input_dim

        act_fn = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[activation]

        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(act_fn())
            layers.append(nn.Dropout(0.1))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @staticmethod
    def fit_model(
        geometry: TreeKernelGeometry,
        y_train: np.ndarray,
        hidden_dims: List[int] = (64, 32),
        activation: str = "relu",
        learning_rate: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        validation_split: float = 0.1,
        patience: int = 20,
        device: str = "cpu",
        verbose: bool = True,
    ) -> Tuple[MLPValueHead, Dict]:
        """Factory: create, train, and return an MLP value head + history.

        The MLP learns V(φ(x)) directly on the sparse one-hot leaf
        features from the GBDT geometry.
        """
        # Prepare data
        onehot = geometry.to_onehot(geometry.leaf_indices_train_)
        X_dense = torch.from_numpy(onehot.toarray()).float()
        y_t = torch.from_numpy(y_train).float()

        n_val = max(1, int(X_dense.shape[0] * validation_split))
        perm = torch.randperm(X_dense.shape[0])
        X_tr, y_tr = X_dense[perm[:-n_val]], y_t[perm[:-n_val]]
        X_val, y_val = X_dense[perm[-n_val:]], y_t[perm[-n_val:]]

        # Model
        model = MLPValueHead(
            geometry.total_leaves_,
            hidden_dims=hidden_dims,
            activation=activation,
        ).to(device)

        optimizer = optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        loss_fn = nn.MSELoss()

        history = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_state = None
        stall = 0

        for ep in range(epochs):
            model.train()
            perm_ep = torch.randperm(X_tr.shape[0])
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, X_tr.shape[0], batch_size):
                idx = perm_ep[start : start + batch_size]
                xb, yb = X_tr[idx], y_tr[idx]
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            # Validation
            model.eval()
            with torch.no_grad():
                X_val_d = X_val.to(device)
                y_val_d = y_val.to(device)
                val_loss = loss_fn(model(X_val_d), y_val_d).item()

            tr_loss = epoch_loss / n_batches
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)

            if verbose and (ep + 1) % 50 == 0:
                print(
                    f"  [MLP] ep {ep+1:3d}  "
                    f"train {tr_loss:.5f}  val {val_loss:.5f}"
                )

            # Early stopping
            if val_loss < best_val:
                best_val = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    if verbose:
                        print(f"  [MLP] early stop at ep {ep+1}")
                    break

            scheduler.step()

        # Restore best weights
        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        return model, history

    @staticmethod
    def predict_model(
        model: MLPValueHead,
        geometry: TreeKernelGeometry,
        X_test: np.ndarray,
        device: str = "cpu",
    ) -> np.ndarray:
        """Predict using a trained MLP value head."""
        onehot = geometry.to_onehot(geometry.transform(X_test))
        X_t = torch.from_numpy(onehot.toarray()).float().to(device)
        model.eval()
        with torch.no_grad():
            return model(X_t).cpu().numpy()


# ═══════════════════════════════════════════════════════════
#  Full GNW Hybrid Model
# ═══════════════════════════════════════════════════════════

class GNWHybridRegressor:
    """Generalized Nadaraya–Watson hybrid regressor.

    Combines:
      1. GBDT-learned geometry (Q/K) via hard tree routing
      2. Learned value representation (V) via KRR or MLP
      3. Zero-temperature Q·K·V attention aggregation

    Parameters
    ----------
    gbdt_params : dict, optional
        Parameters passed to LightGBM.
    value_head : str
        ``"krr"`` or ``"mlp"``.
    krr_alpha : float
        Ridge regularisation for KRR head.  Ignored for MLP.
    mlp_params : dict, optional
        Parameters forwarded to ``MLPValueHead.fit_model``.
    device : str
        ``"cpu"`` or ``"cuda"``.
    """

    def __init__(
        self,
        gbdt_params: Optional[Dict] = None,
        value_head: str = "krr",
        krr_alpha: float = 1.0,
        mlp_params: Optional[Dict] = None,
        device: str = "cpu",
    ):
        self.gbdt_params = gbdt_params
        self.value_head_type = value_head
        self.krr_alpha = krr_alpha
        self.mlp_params = mlp_params or {}
        self.device = device

        self.geometry_: Optional[TreeKernelGeometry] = None
        self.value_head_: Union[KRRValueHead, MLPValueHead, None] = None
        self.value_head_mlp_: Optional[MLPValueHead] = None
        self.training_history_: Optional[Dict] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> GNWHybridRegressor:
        """Full fitting pipeline.

        1. Fit GBDT → extract leaf geometry (Q/K)
        2. Fit value head V on leaf features
        """
        # Phase 1: Geometry
        self.geometry_ = TreeKernelGeometry(self.gbdt_params)
        self.geometry_.fit(X, y)

        # Phase 2: Values
        if self.value_head_type == "krr":
            vh = KRRValueHead(alpha=self.krr_alpha)
            vh.fit(self.geometry_, y)
            self.value_head_ = vh
            self.training_history_ = {
                "method": "krr",
                "alpha": self.krr_alpha,
                "n_trees": int(self.geometry_.n_trees_),
                "n_leaves": int(self.geometry_.total_leaves_),
            }

        elif self.value_head_type == "mlp":
            model, hist = MLPValueHead.fit_model(
                self.geometry_,
                y,
                device=self.device,
                verbose=False,
                **self.mlp_params,
            )
            self.value_head_mlp_ = model
            self.value_head_ = model  # uniform interface
            self.training_history_ = {
                "method": "mlp",
                "history": hist,
                "n_trees": int(self.geometry_.n_trees_),
                "n_leaves": int(self.geometry_.total_leaves_),
            }
        else:
            raise ValueError(
                f"Unknown value_head: {self.value_head_type}. "
                f"Use 'krr' or 'mlp'."
            )

        return self

    def predict(
        self,
        X: np.ndarray,
        attention_form: bool = False,
        temperature: float = 0.0,
    ) -> np.ndarray:
        """Predict on new data.

        Parameters
        ----------
        X : ndarray, shape (n_test, n_features)
        attention_form : bool
            If True, explicitly compute via Q·K·V attention formulation.
            Only meaningful for KRR head (MLP predicts directly).
        temperature : float
            Softmax temperature for attention form (experimental).
            0.0 = zero-temperature hard tree routing.

        Returns
        -------
        y_pred : ndarray, shape (n_test,)
        """
        assert self.geometry_ is not None, "Call fit() first."

        if self.value_head_type == "krr":
            if attention_form:
                return self.value_head_.predict_attention(
                    self.geometry_, X, temperature=temperature
                )
            # Efficient per-tree aggregation (equivalent to Q·K·V)
            return self.value_head_.predict(self.geometry_, X)

        elif self.value_head_type == "mlp":
            return MLPValueHead.predict_model(
                self.value_head_mlp_, self.geometry_, X, device=self.device
            )

        raise RuntimeError(f"Unknown head: {self.value_head_type}")

    def get_attention_weights(
        self, X_test: np.ndarray
    ) -> np.ndarray:
        """Return attention weight matrix for test samples over training.

        A[i, j] = K_tree(x_test_i, x_train_j) / Σ_k K_tree(x_test_i, x_train_k)

        This is the *normalized attention distribution* over training
        samples for each test query, using the tree kernel as the
        similarity measure (zero-temperature formulation).

        Returns
        -------
        ndarray, shape (n_test, n_train)
        """
        assert self.geometry_ is not None
        leaf_test = self.geometry_.transform(X_test)
        K_test = self.geometry_.tree_kernel_precomputed(leaf_test)
        row_sums = K_test.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        return K_test / row_sums

    def summary(self) -> Dict:
        """Return a dictionary summarising the fitted model."""
        assert self.geometry_ is not None
        return {
            "value_head": self.value_head_type,
            "n_trees": int(self.geometry_.n_trees_),
            "total_leaves": int(self.geometry_.total_leaves_),
            "n_training_samples": len(self.geometry_.leaf_indices_train_),
            "training_history": self.training_history_,
        }


# ═══════════════════════════════════════════════════════════
#  Baseline — Standard GBDT
# ═══════════════════════════════════════════════════════════

def train_gbdt_baseline(
    X: np.ndarray, y: np.ndarray, params: Optional[Dict] = None
) -> lgb.LGBMRegressor:
    """Conventional GBDT baseline.

    Trains a standard gradient-boosted tree with the same parameters
    used for geometry extraction, for direct comparison.
    """
    p = dict(
        boosting_type="gbdt",
        num_leaves=31,
        n_estimators=200,
        learning_rate=0.1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        verbosity=-1,
    )
    if params:
        p.update(params)
    model = lgb.LGBMRegressor(**p)
    model.fit(X, y)
    return model


# ═══════════════════════════════════════════════════════════
#  Diagnostics  —  leaf-value analysis
# ═══════════════════════════════════════════════════════════

def region_bias_diagnostic(
    geometry: TreeKernelGeometry, y_train: np.ndarray
) -> Dict:
    """Compute per-leaf target statistics.

    These diagnostics help decide whether KRR or MLP is more appropriate
    as the value head:

    - Low within-leaf variance  +  high R²(leaf mean)  → KRR is sufficient
    - High within-leaf variance  +  low R²(leaf mean)  → MLP needed

    Returns
    -------
    dict with keys:
      - mean_within_leaf_var  : average target variance within leaves
      - median_leaf_size      : median samples per leaf
      - r2_leaf_mean          : R² if predicting with leaf-wise mean target
                                (averaged across all trees)
      - n_leaves_used         : how many leaves have ≥ 1 sample
    """
    leaf_idx = geometry.leaf_indices_train_
    T = geometry.n_trees_
    within_leaf_vars = []
    leaf_sizes = []

    for t in range(T):
        n_l = int(geometry.n_leaves_per_tree_[t])
        for l in range(n_l):
            mask = leaf_idx[:, t] == l
            sz = mask.sum()
            if sz > 1:
                within_leaf_vars.append(float(np.var(y_train[mask])))
                leaf_sizes.append(int(sz))

    # R² of averaged leaf-mean predictor across all trees
    leaf_mean_pred = np.zeros_like(y_train, dtype=np.float64)
    for t in range(T):
        n_l = int(geometry.n_leaves_per_tree_[t])
        for l in range(n_l):
            mask = leaf_idx[:, t] == l
            if mask.any():
                leaf_mean_pred[mask] += y_train[mask].mean()
    leaf_mean_pred /= max(T, 1)
    r2 = float(r2_score(y_train, leaf_mean_pred))

    return {
        "mean_within_leaf_var": float(np.mean(within_leaf_vars))
        if within_leaf_vars
        else 0.0,
        "median_leaf_size": int(np.median(leaf_sizes)) if leaf_sizes else 0,
        "r2_leaf_mean": r2,
        "n_leaves_used": len(leaf_sizes),
    }
