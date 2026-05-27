"""Value heads (V) for the GNW attention mechanism.

Two options for learning V from frozen leaf embeddings:

1. **KRRValueHead** — Kernel Ridge Regression on leaf features or tree
   kernel. Principled closed-form solution, strong regularization.
2. **MLPValueHead** — Small neural network (2-3 hidden layers) on leaf
   embeddings. More expressive, trained with AdamW.

In the GNW pipeline, the value head replaces the default GBDT leaf scores,
providing a regularized refit on the tree-defined partition geometry.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.optim as optim


# ======================================================================
# KRR Value Head
# ======================================================================

class KRRValueHead:
    """Kernel Ridge Regression value head.

    Learns V: leaf_features -> target value using a kernel method.
    The kernel can be the tree kernel, RBF, or polynomial kernel.

    Parameters
    ----------
    alpha : float, default=1.0
        Ridge regularization strength. Higher = more regularization.
    kernel : str, default='rbf'
        Kernel type. One of {'rbf', 'poly', 'linear', 'tree'}.
        Use 'tree' for the explicit tree co-occurrence kernel.
    gamma : float, optional
        RBF/poly kernel width. If None, set to 1/n_features.
    degree : int, default=3
        Polynomial kernel degree.
    coef0 : float, default=1
        Polynomial kernel intercept.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1.0,
    ):
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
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
        X : ndarray of shape (n_samples, n_features)
            Leaf embedding features (e.g., one-hot vectors).
        y : ndarray of shape (n_samples,)
            Target values.
        kernel_matrix : ndarray of shape (n_samples, n_samples), optional
            Precomputed kernel matrix. If provided, use this instead of
            computing from X. This is how the tree kernel is used.

        Returns
        -------
        self
        """
        from sklearn.kernel_ridge import KernelRidge

        kernel_params: Dict[str, Any] = {"kernel": self.kernel}
        if self.kernel == "rbf":
            kernel_params["gamma"] = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
        elif self.kernel == "poly":
            kernel_params["degree"] = self.degree
            kernel_params["gamma"] = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
            kernel_params["coef0"] = self.coef0
        elif self.kernel == "precomputed":
            kernel_params["gamma"] = None

        if kernel_matrix is not None and self.kernel == "precomputed":
            # Use precomputed kernel
            self.model = KernelRidge(alpha=self.alpha, kernel="precomputed")
            self.model.fit(kernel_matrix, y)
            self.X_fit_ = X
        else:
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

        Parameters
        ----------
        kernel_matrix : ndarray of shape (n_samples, n_train)
            Kernel between test and training samples.

        Returns
        -------
        predictions : ndarray of shape (n_samples,)
        """
        if self.model is None:
            raise RuntimeError("KRRValueHead not fitted. Call .fit() first.")
        # KRR dual prediction: K(test, train) @ dual_coef_
        return (kernel_matrix @ self.model.dual_coef_.T).ravel()


# ======================================================================
# MLP Value Head
# ======================================================================

class MLPValueHead:
    """Small neural network value head.

    Learns V: leaf_features -> target value via a compact MLP with
    ReLU activations, batch normalization, and AdamW optimization.

    Parameters
    ----------
    input_dim : int
        Dimensionality of leaf embedding features.
    hidden_dims : list of int, default=[64, 32]
        Sizes of hidden layers.
    activation : str, default='relu'
        Activation function. One of {'relu', 'gelu', 'tanh'}.
    learning_rate : float, default=1e-3
        AdamW learning rate.
    epochs : int, default=200
        Number of training epochs.
    batch_size : int, default=256
        Minibatch size.
    weight_decay : float, default=1e-4
        AdamW weight decay (L2 regularization).
    dropout : float, default=0.0
        Dropout rate between hidden layers.
    use_batch_norm : bool, default=True
        Whether to use batch normalization.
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
        dropout: float = 0.0,
        use_batch_norm: bool = True,
        device: str = "cpu",
        verbose: bool = False,
        random_state: int = 42,
    ):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [64, 32]
        self.activation = activation
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        self.device = device
        self.verbose = verbose
        self.random_state = random_state

        torch.manual_seed(random_state)
        self._build_network()

    def _build_network(self) -> None:
        """Construct the MLP architecture."""
        layers: List[nn.Module] = []
        prev_dim = self.input_dim

        act_fn = {"relu": nn.ReLU(), "gelu": nn.GELU(), "tanh": nn.Tanh()}[self.activation]

        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(h_dim))
            layers.append(act_fn)
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers).to(self.device)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "MLPValueHead":
        """Train the MLP value head.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Leaf embedding features.
        y : ndarray of shape (n_samples,)
            Target values.
        X_val : ndarray, optional
            Validation features for early stopping.
        y_val : ndarray, optional
            Validation targets.

        Returns
        -------
        self
        """
        optimizer = optim.AdamW(
            self.net.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X), torch.FloatTensor(y)
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, drop_last=False
        )

        best_val_loss = float("inf")
        patience = 20
        no_improve = 0

        for epoch in range(self.epochs):
            self.net.train()
            total_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                pred = self.net(batch_X).squeeze(-1)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation
            if X_val is not None and y_val is not None:
                self.net.eval()
                with torch.no_grad():
                    val_pred = self.net(torch.FloatTensor(X_val).to(self.device)).squeeze(-1)
                    val_loss = criterion(val_pred, torch.FloatTensor(y_val).to(self.device)).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    no_improve = 0
                else:
                    no_improve += 1

                if no_improve >= patience:
                    if self.verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

            if self.verbose and (epoch + 1) % 20 == 0:
                avg_loss = total_loss / len(loader)
                msg = f"Epoch {epoch + 1}/{self.epochs} | Train Loss: {avg_loss:.6f}"
                if X_val is not None:
                    msg += f" | Val Loss: {val_loss:.6f}"
                print(msg)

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
        self.net.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            pred = self.net(X_t).squeeze(-1).cpu().numpy()
        return pred

    def save(self, path: str) -> None:
        """Save model weights."""
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> "MLPValueHead":
        """Load model weights."""
        self.net.load_state_dict(torch.load(path, map_location=self.device))
        self.net.to(self.device)
        return self


# ======================================================================
# Baseline V Heads
# ======================================================================

class IdentityValueHead:
    """Dummy value head that returns raw training labels.

    Used as a baseline: if V = y (raw labels), the attention
    aggregation is classical Nadaraya-Watson kernel regression
    with the tree kernel.
    """

    def __init__(self):
        self.train_y: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IdentityValueHead":
        self.train_y = y.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return training labels (requires matching training indices)."""
        if self.train_y is None:
            raise RuntimeError("Not fitted.")
        return self.train_y


class LinearValueHead:
    """Linear regression value head on leaf features.

    Lightweight baseline: fits a linear model (with ridge regularization)
    on the one-hot leaf embeddings.
    """

    def __init__(self, alpha: float = 1.0):
        from sklearn.linear_model import Ridge
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearValueHead":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).ravel()
