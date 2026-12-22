"""
PyTorch MLP for the Week 5 experiments.

The network is deliberately small: two hidden layers with ReLU and dropout,
followed by a single logit. Training uses binary cross-entropy with logits and
Adam, and keeps the epoch with the best validation PR-AUC (early stopping).

Inputs should be standardised first. Fit the scaler on training rows only, then
transform validation and test with that same scaler.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    """Feed-forward network: input -> (Linear + ReLU + Dropout)* -> logit."""

    def __init__(
        self,
        n_features: int,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        layers: list[nn.Module] = []
        previous = n_features
        for size in hidden_sizes:
            layers.extend([nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)])
            previous = size
        layers.append(nn.Linear(previous, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass
class MLPTrainingResult:
    """A trained model plus the bookkeeping needed for the notebook/report."""

    model: MLP
    history: list[dict[str, float]]
    best_epoch: int
    best_val_pr_auc: float
    device: torch.device

    def predict_proba(self, X) -> np.ndarray:
        """Return ``[P(licit), P(illicit)]`` for each row, like scikit-learn."""
        self.model.eval()
        features = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        with torch.no_grad():
            illicit_probability = torch.sigmoid(self.model(features)).cpu().numpy()
        return np.column_stack([1.0 - illicit_probability, illicit_probability])


def _to_float_tensor(values) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values, dtype=np.float32))


def train_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    hidden_sizes: tuple[int, ...] = (64, 32),
    dropout: float = 0.2,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 100,
    patience: int = 10,
    pos_weight: float | None = None,
    random_state: int = 42,
    device: str | None = None,
) -> MLPTrainingResult:
    """Train the MLP and keep the epoch with the best validation PR-AUC.

    Parameters
    ----------
    X_train, X_val:
        Standardised feature matrices. Fit the scaler on training rows only.
    y_train, y_val:
        Binary labels (0 = licit, 1 = illicit).
    hidden_sizes:
        Width of each hidden layer.
    dropout:
        Dropout probability after each hidden layer.
    learning_rate, weight_decay:
        Adam optimiser settings.
    batch_size:
        Mini-batch size.
    max_epochs:
        Upper bound on training epochs.
    patience:
        Stop after this many epochs without a validation PR-AUC improvement.
    pos_weight:
        Optional weight for the illicit class in the loss. ``None`` keeps the
        loss unweighted; pass the licit-to-illicit ratio to mimic class weights.
    random_state:
        Seed for weights, dropout and batch order.
    device:
        ``"cpu"`` or ``"cuda"``; defaults to CPU.

    Returns
    -------
    MLPTrainingResult
        Best model, per-epoch history, best epoch and best validation PR-AUC.
    """
    torch.manual_seed(random_state)
    resolved_device = torch.device(device or "cpu")

    X_train_tensor = _to_float_tensor(X_train)
    y_train_tensor = _to_float_tensor(y_train)
    X_val_tensor = _to_float_tensor(X_val).to(resolved_device)
    y_val_np = np.asarray(y_val).ravel()

    generator = torch.Generator().manual_seed(random_state)
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    model = MLP(
        n_features=X_train_tensor.shape[1],
        hidden_sizes=hidden_sizes,
        dropout=dropout,
    ).to(resolved_device)

    if pos_weight is None:
        criterion = nn.BCEWithLogitsLoss()
    else:
        weight = torch.tensor([float(pos_weight)], device=resolved_device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    history: list[dict[str, float]] = []
    best_state: dict | None = None
    best_epoch = 0
    best_val_pr_auc = float("-inf")
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_loss = 0.0
        rows_seen = 0

        for features, labels in train_loader:
            features = features.to(resolved_device)
            labels = labels.to(resolved_device)

            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(labels)
            rows_seen += len(labels)

        model.eval()
        with torch.no_grad():
            val_probability = torch.sigmoid(model(X_val_tensor)).cpu().numpy()

        if len(np.unique(y_val_np)) == 2:
            val_pr_auc = float(average_precision_score(y_val_np, val_probability))
        else:
            val_pr_auc = float("nan")

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / rows_seen,
                "val_pr_auc": val_pr_auc,
            }
        )

        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return MLPTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val_pr_auc,
        device=resolved_device,
    )
