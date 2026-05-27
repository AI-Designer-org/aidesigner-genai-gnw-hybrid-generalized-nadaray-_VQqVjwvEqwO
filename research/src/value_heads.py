"""
Value Heads — custom value representations (V) for the GNW operator.

After the GBDT geometry is frozen, the default scalar leaf scores are
discarded and replaced with a *value head* — either a Kernel Ridge
Regression (KRR) or a small MLP — trained on the leaf features.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional

from sklearn.kernel_ridge import KernelRidge

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# ======================================================================
# Abstract base
# ======================================================================
class BaseValueHead(ABC):
    """Interface for a value head mapping leaf features → scalar values."""

    @abstractmethod
    def fit(self, Phi: np.ndarray, y: np.ndarray, **kwargs) -> "BaseValueHead":
        ...

    @abstractmethod
    def predict(self, Phi: np.ndarray) -> np.ndarray:
        ...


# ======================================================================
# Identity (baseline — raw labels)
# ======================================================================
class IdentityValueHead(BaseValueHead):
    """Returns raw training labels as values. Used as a baseline.

    This head underperforms on held-out data (no regularization) and is
    included only to validate the GNW pipeline end-to-end.
    """

    def __init__(self):
        self.train_values_: Optional[np.ndarray] = None

    def fit(self, Phi: np.ndarray, y: np.ndarray, **kwargs) -> "IdentityValueHead":
        self.train_values_ = np.asarray(y).ravel().copy()
        return self

    def predict(self, Phi: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "IdentityValueHead stores training labels directly. "
            "Use .train_values_ for attention aggregation."
        )


# ======================================================================
# KRR Value Head
# ======================================================================
class KRRValueHead(BaseValueHead):
    """Regularized value head using the tree kernel.

    Because the tree kernel :math:`K(x,x') = \\langle\\phi(x), \\phi(x')\\rangle`
    is a *linear* kernel in the leaf-embedding space, KRR can be fit either:

    - via ``kernel='precomputed'`` using the dense tree-kernel matrix, or
    - via ``kernel='linear'`` on the sparse leaf embedding directly.

    The ``use_tree_kernel=True`` (default) path computes the :math:`n \\times n`
    kernel explicitly; this is exact but costs :math:`O(n^2 T)`.
    Use ``use_tree_kernel=False`` to rely on sklearn's sparse-linear path.
    """

    def __init__(self, alpha: float = 0.1, use_tree_kernel: bool = True):
        self.alpha = alpha
        self.use_tree_kernel = use_tree_kernel
        self.model_: Optional[KernelRidge] = None
        self.Phi_train_: Optional[np.ndarray] = None
        self.dual_coef_: Optional[np.ndarray] = None

    def fit(self, Phi: np.ndarray, y: np.ndarray, **kwargs) -> "KRRValueHead":
        """Fit KRR.

        Parameters
        ----------
        Phi : ndarray or sparse matrix, shape (n, d)
            Leaf-embedding features (sparse one-hot).
        y : ndarray of shape (n,)
            Target values.
        """
        from scipy.sparse import issparse

        y = np.asarray(y).ravel()
        self.Phi_train_ = Phi

        if self.use_tree_kernel:
            # Precompute the dense tree kernel: K = Phi @ Phi^T
            K_train = self._compute_kernel(Phi)
            self.model_ = KernelRidge(alpha=self.alpha, kernel="precomputed")
            self.model_.fit(K_train, y)
        else:
            # Sparse linear path
            self.model_ = KernelRidge(alpha=self.alpha, kernel="linear")
            self.model_.fit(Phi, y)

        return self

    def predict(self, Phi: np.ndarray) -> np.ndarray:
        """Predict values from leaf embeddings.

        Parameters
        ----------
        Phi : ndarray or sparse matrix, shape (m, d)

        Returns
        -------
        y_pred : ndarray of shape (m,)
        """
        if self.model_ is None:
            raise RuntimeError("KRRValueHead not fitted.")

        if self.use_tree_kernel:
            K_test = self._compute_kernel(Phi, self.Phi_train_)
            return self.model_.predict(K_test).ravel()
        else:
            return self.model_.predict(Phi).ravel()

    def _compute_kernel(self, Phi_a, Phi_b=None):
        """Compute :math:`\\Phi_a \\Phi_b^T` (tree kernel)."""
        from scipy.sparse import issparse

        if Phi_b is None:
            Phi_b = Phi_a

        # Sparse-sparse or sparse-dense product
        if issparse(Phi_a) or issparse(Phi_b):
            return (Phi_a @ Phi_b.T).toarray()
        return Phi_a @ Phi_b.T

    def __repr__(self) -> str:
        return f"KRRValueHead(alpha={self.alpha}, tree_kernel={self.use_tree_kernel})"


# ======================================================================
# MLP Value Head  (PyTorch)
# ======================================================================
class LeafMLP(nn.Module):
    """Small MLP on top of leaf-membership embeddings.

    Uses an ``nn.EmbeddingBag`` (sum over trees) to produce a dense
    vector from the sparse leaf indices, then a 2-layer MLP.
    """

    def __init__(
        self,
        total_leaves: int,
        n_trees: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_trees = n_trees
        self.embedding_bag = nn.EmbeddingBag(total_leaves, embedding_dim, mode="sum")
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, leaf_indices: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        leaf_indices : LongTensor of shape (batch, n_trees)
            Global leaf indices.

        Returns
        -------
        values : Tensor of shape (batch,)
        """
        batch_size = leaf_indices.shape[0]
        offsets = torch.arange(0, batch_size * self.n_trees, self.n_trees,
                               device=leaf_indices.device)
        flat = leaf_indices.reshape(-1)
        x = self.embedding_bag(flat, offsets)  # (batch, embedding_dim)
        return self.net(x).squeeze(-1)  # (batch,)


class MLPValueHead(BaseValueHead):
    """Value head using a small PyTorch MLP on leaf features.

    The MLP learns *vector-valued* leaf representations (via
    EmbeddingBag) and maps them to scalars through a 2-layer network.
    """

    def __init__(
        self,
        total_leaves: int,
        n_trees: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        learning_rate: float = 1e-2,
        epochs: int = 200,
        batch_size: int = 64,
        weight_decay: float = 1e-5,
        device: str = "cpu",
        verbose: bool = False,
    ):
        self.total_leaves = total_leaves
        self.n_trees = n_trees
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.device = torch.device(device)
        self.verbose = verbose

        self.model_: Optional[LeafMLP] = None
        self.loss_history_: list = []

    def fit(self, Phi, y: np.ndarray, **kwargs) -> "MLPValueHead":
        """Train the MLP on leaf-embedding features.

        Parameters
        ----------
        Phi : ndarray of shape (n, total_leaves) — used for global leaf indices
            OR callable that provides global leaf indices.
        y : ndarray of shape (n,)
        """
        y = np.asarray(y).ravel()

        # Expects global leaf indices of shape (n, n_trees)
        from scipy.sparse import issparse
        if issparse(Phi):
            # Recover leaf indices from sparse one-hot — this requires the
            # caller to pass leaf_indices via kwargs or reconstruct.
            leaf_indices = kwargs.get("leaf_indices", None)
            if leaf_indices is None:
                raise ValueError(
                    "MLPValueHead needs `leaf_indices` (n, n_trees) via kwargs "
                    "when Phi is sparse."
                )
        elif isinstance(Phi, np.ndarray) and Phi.ndim == 2 and Phi.shape[1] == self.total_leaves:
            # Dense one-hot — reconstruct indices
            # This is expensive; prefer passing leaf_indices directly.
            leaf_indices = kwargs.get("leaf_indices", None)
            if leaf_indices is None:
                raise ValueError(
                    "Pass `leaf_indices` (ndarray (n, n_trees)) via kwargs to fit()."
                )
        else:
            leaf_indices = Phi  # Assume it's already global indices
            self.n_trees = leaf_indices.shape[1]

        self.model_ = LeafMLP(
            total_leaves=self.total_leaves,
            n_trees=self.n_trees,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
        ).to(self.device)

        dataset = TensorDataset(
            torch.as_tensor(leaf_indices, dtype=torch.long),
            torch.as_tensor(y, dtype=torch.float32),
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        loss_fn = nn.MSELoss()

        self.loss_history_ = []
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for batch_idx, (idx_batch, y_batch) in enumerate(loader):
                idx_batch = idx_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                pred = self.model_(idx_batch)
                loss = loss_fn(pred, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx_batch)
            scheduler.step()
            epoch_loss /= len(dataset)
            self.loss_history_.append(epoch_loss)
            if self.verbose and (epoch % 50 == 0 or epoch == 1):
                print(f"  [MLPValueHead] Epoch {epoch:4d}  Loss {epoch_loss:.4f}")

        return self

    def predict(self, leaf_indices: np.ndarray) -> np.ndarray:
        """Predict values from global leaf indices.

        Parameters
        ----------
        leaf_indices : ndarray of shape (m, n_trees)

        Returns
        -------
        values : ndarray of shape (m,)
        """
        if self.model_ is None:
            raise RuntimeError("MLPValueHead not fitted.")

        self.model_.eval()
        with torch.no_grad():
            idx_t = torch.as_tensor(leaf_indices, dtype=torch.long, device=self.device)
            # Process in batches to avoid OOM
            preds = []
            for i in range(0, len(idx_t), self.batch_size * 4):
                batch = idx_t[i:i + self.batch_size * 4]
                preds.append(self.model_(batch).cpu().numpy())
        return np.concatenate(preds, axis=0)

    def __repr__(self) -> str:
        return (
            f"MLPValueHead(emb={self.embedding_dim}, "
            f"hid={self.hidden_dim}, lr={self.learning_rate})"
        )
