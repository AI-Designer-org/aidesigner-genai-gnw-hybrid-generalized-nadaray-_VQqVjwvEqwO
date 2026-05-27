"""Value heads (V) for the GNW attention mechanism.

Two options for learning V from frozen leaf embeddings:

  Option A — KRRValueHead:
    Kernel Ridge Regression on the tree kernel matrix.
    Closed-form solution: (K_tree + αI) β = y.
    The dual coefficients β ARE the VALUE representations V.
    This is a linear model in the RKHS of the tree kernel.

  Option B — MLPValueHead:
    Small neural network (2-3 hidden layers) on the dense one-hot
    leaf features φ(x). Learns V = MLP(φ(x)) with AdamW, dropout,
    batch norm, cosine LR schedule, and early stopping.
    Provides non-linear intra-leaf value modeling.

Both inherit from AbstractValueHead — an abstract base class that
enforces the fit/predict interface.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ======================================================================
# Abstract Base Class
# ======================================================================

class AbstractValueHead(ABC, nn.Module):
    """Base class for GNW value heads.

    A value head learns V : leaf_features → target_value.
    Subclasses must implement forward() for the learned mapping.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict target value from leaf features.

        Parameters
        ----------
        x : torch.Tensor of shape (B, input_dim)
            Leaf embedding features (one-hot or kernel features).

        Returns
        -------
        predictions : torch.Tensor of shape (B, 1)
            Predicted V values.
        """
        pass

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "AbstractValueHead":
        """Fit the value head on frozen leaf embeddings."""
        pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict V values from leaf features (NumPy interface).

        Parameters
        ----------
        X : ndarray of shape (n_samples, input_dim)
            Leaf embedding features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        self.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X, dtype=torch.float32)
            pred = self.forward(X_t).squeeze(-1).cpu().numpy()
        return pred


# ======================================================================
# KRR Value Head (not a torch Module, uses sklearn)
# ======================================================================

class KRRValueHead:
    """Kernel Ridge Regression value head.

    Learns V via closed-form KRR on the tree kernel matrix.
    Solves:  (K_tree + αI) β = y
    where K_tree is the N×N tree kernel.

    The dual coefficients β become the VALUE representations, and
    prediction is the attention aggregation:  ŷ_test = K_test @ β.

    Parameters
    ----------
    alpha : float, default=1.0
        Ridge regularization strength. Higher = more regularization.
    kernel : str, default='precomputed'
        Kernel type. Use 'precomputed' for the tree kernel matrix.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        kernel: str = "precomputed",
    ):
        self.alpha = alpha
        self.kernel = kernel
        self.model: Any = None
        self.X_fit_: Optional[np.ndarray] = None
        self.dual_coef_: Optional[np.ndarray] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        kernel_matrix: Optional[np.ndarray] = None,
    ) -> "KRRValueHead":
        """Fit the KRR value head.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features) — unused with precomputed kernel
        y : ndarray of shape (n_samples,)
            Target values.
        kernel_matrix : ndarray of shape (n_samples, n_samples), optional
            Precomputed tree kernel matrix. If provided, use this instead
            of computing from X.

        Returns
        -------
        self
        """
        from sklearn.kernel_ridge import KernelRidge

        if kernel_matrix is not None and self.kernel == "precomputed":
            # Fit on precomputed tree kernel
            self.model = KernelRidge(alpha=self.alpha, kernel="precomputed")
            self.model.fit(kernel_matrix, y)
            self.X_fit_ = X

            # Store dual coefficients explicitly for attention semantics
            self.dual_coef_ = self.model.dual_coef_.ravel()  # (n_samples,)
        else:
            # Fit on raw features with specified kernel
            kernel_params: Dict[str, Any] = {"kernel": self.kernel}
            self.model = KernelRidge(alpha=self.alpha, **kernel_params)
            self.model.fit(X, y)
            self.X_fit_ = X

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict V values from leaf features.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Leaf embedding features.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.model is None:
            raise RuntimeError("KRRValueHead not fitted. Call .fit() first.")
        return self.model.predict(X).ravel()

    def predict_with_kernel(self, kernel_matrix: np.ndarray) -> np.ndarray:
        """Predict using a precomputed kernel matrix.

        Implements the direct attention aggregation:
          ŷ_test = K_test @ β

        Parameters
        ----------
        kernel_matrix : ndarray of shape (n_test, n_train)
            Kernel matrix between test and training samples.

        Returns
        -------
        predictions : ndarray of shape (n_test,)
        """
        if self.dual_coef_ is None:
            if self.model is None:
                raise RuntimeError("KRRValueHead not fitted.")
            self.dual_coef_ = self.model.dual_coef_.ravel()
        return kernel_matrix @ self.dual_coef_  # (n_test,)


# ======================================================================
# PyTorch MLP Value Head
# ======================================================================

class _ValueMLP(nn.Module):
    """Internal MLP network for the value head.

    Architecture:
      φ(x) → Linear(d_in, h_1) → BatchNorm → Activation → Dropout
           → Linear(h_1, h_2) → BatchNorm → Activation → Dropout
           → Linear(h_2, 1)

    Shape convention: (B, input_dim) throughout.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        activation: str = "relu",
        dropout: float = 0.0,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim

        act_fn: nn.Module
        if activation == "relu":
            act_fn = nn.ReLU(inplace=False)
        elif activation == "gelu":
            act_fn = nn.GELU()
        elif activation == "tanh":
            act_fn = nn.Tanh()
        else:
            raise ValueError(f"Unknown activation: {activation}")

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))           # (B, prev_dim) -> (B, h_dim)
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))            # (B, h_dim)
            layers.append(act_fn)
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))              # (B, h_dim)
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))                   # (B, h_last) -> (B, 1)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor of shape (B, input_dim)
            Leaf embedding features.

        Returns
        -------
        torch.Tensor of shape (B, 1)
            Predicted V values.
        """
        return self.net(x)  # (B, input_dim) -> (B, 1)


class MLPValueHead(AbstractValueHead):
    """Small neural network value head with AdamW optimization.

    Learns V: leaf_features → target value via a compact MLP with
    dropout, batch norm, cosine annealing, and early stopping.

    Parameters
    ----------
    input_dim : int
        Dimensionality of leaf embedding features (total leaves L).
    hidden_dims : list of int, default=[64, 32]
        Sizes of hidden layers.
    activation : str, default='relu'
        Activation function: 'relu', 'gelu', or 'tanh'.
    learning_rate : float, default=1e-3
        AdamW learning rate.
    epochs : int, default=200
        Maximum number of training epochs.
    batch_size : int, default=256
        Minibatch size.
    weight_decay : float, default=1e-4
        AdamW weight decay (L2 regularization).
    dropout : float, default=0.1
        Dropout rate between hidden layers.
    use_batch_norm : bool, default=True
        Whether to use batch normalization.
    patience : int, default=20
        Early stopping patience (epochs without improvement).
    lr_scheduler : str, default='cosine'
        Learning rate scheduler: 'cosine', 'plateau', or 'none'.
    grad_clip_norm : float, default=1.0
        Gradient clipping max norm.
    device : str, default='cpu'
        Device for PyTorch ('cpu' or 'cuda').
    verbose : bool, default=False
        Print training progress.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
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
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [64, 32]
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        self.patience = patience
        self.lr_scheduler = lr_scheduler
        self.grad_clip_norm = grad_clip_norm
        self.device = device
        self.verbose = verbose
        self.random_state = random_state

        torch.manual_seed(random_state)
        self.net = _ValueMLP(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            activation=activation,
            dropout=dropout,
            use_batch_norm=use_batch_norm,
        ).to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict V values (forward through MLP).

        Parameters
        ----------
        x : torch.Tensor of shape (B, input_dim)

        Returns
        -------
        torch.Tensor of shape (B, 1)
        """
        # bf16/fp16 safety: cast to float32 for stable computation
        if x.dtype != torch.float32:
            x = x.float()
        return self.net(x)  # (B, input_dim) -> (B, 1)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "MLPValueHead":
        """Train the MLP value head with AdamW and early stopping.

        Parameters
        ----------
        X : ndarray of shape (n_samples, input_dim)
            Leaf embedding features.
        y : ndarray of shape (n_samples,)
            Target values.
        X_val : ndarray of shape (n_val, input_dim), optional
            Validation features for early stopping.
        y_val : ndarray of shape (n_val,), optional
            Validation targets.

        Returns
        -------
        self
        """
        # Convert to tensors
        X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.as_tensor(y, dtype=torch.float32, device=self.device)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        optimizer: torch.optim.Optimizer
        if self.lr_scheduler == "adamw":
            optimizer = optim.AdamW(
                self.net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        else:
            optimizer = optim.AdamW(
                self.net.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        # Learning rate scheduler
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
        if self.lr_scheduler == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs
            )
        elif self.lr_scheduler == "plateau" and X_val is not None:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5
            )

        criterion = nn.MSELoss()
        best_val_loss = float("inf")
        no_improve = 0

        for epoch in range(self.epochs):
            self.net.train()
            total_loss = 0.0
            n_batches = 0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.forward(batch_X).squeeze(-1)               # (B,)
                loss = criterion(pred, batch_y)                         # scalar
                loss.backward()

                # Gradient clipping for training stability
                if self.grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        self.net.parameters(), self.grad_clip_norm
                    )

                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            # Validation
            if X_val is not None and y_val is not None:
                self.net.eval()
                with torch.no_grad():
                    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=self.device)
                    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)
                    val_pred = self.forward(X_val_t).squeeze(-1)       # (n_val,)
                    val_loss = criterion(val_pred, y_val_t).item()     # scalar

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= self.patience:
                    if self.verbose:
                        print(f"  Early stopping at epoch {epoch + 1}")
                    break

                # Plateau scheduler
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_loss)
            else:
                val_loss = 0.0

            # Step cosine scheduler
            if scheduler is not None and not isinstance(
                scheduler, optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step()

            if self.verbose and (epoch + 1) % 20 == 0:
                avg_loss = total_loss / max(n_batches, 1)
                lr_now = optimizer.param_groups[0]["lr"]
                msg = (
                    f"  Epoch {epoch + 1}/{self.epochs} | "
                    f"Train Loss: {avg_loss:.6f} | LR: {lr_now:.2e}"
                )
                if X_val is not None:
                    msg += f" | Val Loss: {val_loss:.6f}"
                print(msg)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict V values from leaf features (NumPy interface).

        Parameters
        ----------
        X : ndarray of shape (n_samples, input_dim)

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        self.net.eval()
        with torch.no_grad():
            X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            # bf16/fp16 safety: forward() casts to float32
            pred = self.forward(X_t).squeeze(-1).cpu().numpy()
        return pred

    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> "MLPValueHead":
        """Load model weights."""
        self.net.load_state_dict(
            torch.load(path, map_location=self.device)
        )
        self.net.to(self.device)
        return self


# ======================================================================
# Baseline Value Heads
# ======================================================================

class IdentityValueHead:
    """Dummy value head that returns raw training labels.

    Used as a baseline: if V = y (raw labels), the attention
    aggregation is the classical Nadaraya-Watson estimator
    with the tree kernel.
    """

    def __init__(self) -> None:
        self.train_y: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IdentityValueHead":
        """Store training targets as V."""
        self.train_y = y.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return stored training labels (requires matching indices)."""
        if self.train_y is None:
            raise RuntimeError("Not fitted.")
        return self.train_y


class LinearValueHead:
    """Linear regression value head on leaf features (Ridge).

    Lightweight baseline: fits a linear model with L2 regularization
    on the one-hot leaf embeddings. Provides a middle ground between
    KRR (kernel-based) and MLP (non-linear).
    """

    def __init__(self, alpha: float = 1.0) -> None:
        from sklearn.linear_model import Ridge
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearValueHead":
        """Fit ridge regression on leaf features."""
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict from leaf features."""
        return self.model.predict(X).ravel()
