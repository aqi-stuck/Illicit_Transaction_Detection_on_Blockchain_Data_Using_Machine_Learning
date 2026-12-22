"""
Graph Convolutional Network for the Elliptic transaction graph.

The model follows the standard two-layer GCN design (Kipf & Welling):

    input features -> GCNConv -> ReLU -> dropout -> GCNConv -> 2 logits

GCNConv uses degree-normalised neighbour aggregation. Two layers allow
information to travel roughly two hops.

Training uses a step-31 snapshot. Validation and prediction use separate
time-bounded snapshots for each target step, including unknown nodes available
by each cutoff. Label masks alone do not prevent future features from being used
in message passing.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from src.features.temporal_split import TRAIN_STEPS


def graph_through_step(data: Data, last_step: int) -> Data:
    """Return the induced graph of all nodes available through ``last_step``."""
    if "time_step" not in data:
        raise ValueError("Graph must contain time_step for temporal snapshots")
    return data.subgraph(data.time_step <= last_step)


class GCN(nn.Module):
    """Two-layer graph convolutional network."""

    def __init__(
        self,
        n_features: int,
        hidden_channels: int = 64,
        dropout: float = 0.5,
        n_classes: int = 2,
    ) -> None:
        super().__init__()

        self.conv1 = GCNConv(n_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, n_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


@dataclass
class GCNTrainingResult:
    """Trained GCN plus the history needed for plots and the report."""

    model: GCN
    history: list[dict[str, float]]
    best_epoch: int
    best_val_pr_auc: float
    device: torch.device

    def predict_proba(self, data: Data) -> np.ndarray:
        """Return class probabilities for a caller-supplied graph snapshot.

        Use ``graph_through_step`` first: passing the complete graph can expose
        future features to earlier nodes through message passing.
        """
        self.model.eval()
        with torch.no_grad():
            logits = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
            )
            probabilities = torch.softmax(logits, dim=1)
        return probabilities.cpu().numpy()


def _prepare_time_step_batches(
    data: Data,
    node_mask,
    device: torch.device,
) -> tuple[np.ndarray, list[tuple[Data, torch.Tensor, np.ndarray]]]:
    """Build one step-bounded snapshot and target index set per selected step."""
    mask = torch.as_tensor(node_mask, dtype=torch.bool, device=data.time_step.device)
    if mask.ndim != 1 or mask.numel() != data.num_nodes:
        raise ValueError("node_mask must have one entry per node")
    if not mask.any():
        raise ValueError("node_mask must select at least one node")

    batches = []
    steps = torch.unique(data.time_step[mask], sorted=True)
    for step in steps.tolist():
        available = data.time_step <= step
        original_positions = torch.where(available)[0]
        target_positions = torch.where(mask & (data.time_step == step))[0]
        snapshot = graph_through_step(data, int(step))
        target_positions_local = torch.searchsorted(original_positions, target_positions)
        batches.append(
            (
                snapshot.to(device),
                target_positions_local.to(device),
                target_positions.cpu().numpy(),
            )
        )
    return mask.cpu().numpy(), batches


def _score_time_step_batches(
    model: GCN,
    n_nodes: int,
    selected_mask: np.ndarray,
    batches: list[tuple[Data, torch.Tensor, np.ndarray]],
) -> np.ndarray:
    scores = np.full(n_nodes, np.nan, dtype=np.float32)
    model.eval()
    for snapshot, target_positions, original_positions in batches:
        with torch.no_grad():
            logits = model(
                snapshot.x,
                snapshot.edge_index,
            )
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        scores[original_positions] = probabilities[target_positions.cpu().numpy()]

    selected_scores = scores[selected_mask]
    if not np.isfinite(selected_scores).all():
        raise ValueError("Could not produce finite scores for every selected node")
    return selected_scores


def _scores_by_time_step(
    model: GCN,
    data: Data,
    node_mask,
    device: torch.device,
) -> np.ndarray:
    """Score selected nodes using only graph features available at each step."""
    selected_mask, batches = _prepare_time_step_batches(data, node_mask, device)
    return _score_time_step_batches(model, data.num_nodes, selected_mask, batches)


def predict_by_time_step(result: GCNTrainingResult, data: Data, node_mask) -> np.ndarray:
    """Predict masked nodes using step-bounded graph snapshots.

    Nodes within a target step are evaluated together; later steps cannot pass
    features through message passing. This is not transaction-by-transaction
    inference within each step.
    """
    return _scores_by_time_step(result.model, data, node_mask, result.device)


def train_gcn(
    data: Data,
    *,
    hidden_channels: int = 64,
    dropout: float = 0.5,
    learning_rate: float = 0.01,
    weight_decay: float = 5e-4,
    max_epochs: int = 150,
    patience: int = 20,
    pos_weight: float | None = None,
    random_state: int = 42,
    device: str | None = None,
) -> GCNTrainingResult:
    """Train the GCN and keep the epoch with the best validation PR-AUC.

    Parameters
    ----------
    data:
        PyG graph with features, time steps, labels and train/validation masks.
        Training uses nodes through step 31; validation scores each step 32-34
        on a snapshot capped at that step.
    hidden_channels:
        Width of the hidden layer.
    dropout:
        Dropout probability between the two graph convolutions.
    learning_rate, weight_decay:
        Adam optimiser settings.
    max_epochs:
        Upper bound on training epochs.
    patience:
        Stop after this many epochs without a validation PR-AUC improvement.
    pos_weight:
        Optional weight for the illicit class in the cross-entropy loss. Pass
        the training licit-to-illicit ratio to mimic class weighting.
    random_state:
        Seed for weights and dropout.
    device:
        ``"cpu"`` or ``"cuda"``; defaults to CPU.

    Returns
    -------
    GCNTrainingResult
        Best model, per-epoch history, best epoch and best validation PR-AUC.
    """
    torch.manual_seed(random_state)
    resolved_device = torch.device(device or "cpu")
    train_data = graph_through_step(data, max(TRAIN_STEPS)).to(resolved_device)
    val_mask, val_batches = _prepare_time_step_batches(
        data,
        data.val_mask,
        resolved_device,
    )
    if not train_data.train_mask.any():
        raise ValueError("Training snapshot must contain labelled training nodes")
    if not torch.isin(train_data.y[train_data.train_mask], torch.tensor([0, 1], device=resolved_device)).all():
        raise ValueError("Training mask must contain only binary labels")
    y_val = data.y.cpu().numpy()[val_mask]
    if set(np.unique(y_val)) != {0, 1}:
        raise ValueError("Validation mask must contain both binary classes")
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs and patience must be positive")

    model = GCN(
        n_features=train_data.num_features,
        hidden_channels=hidden_channels,
        dropout=dropout,
    ).to(resolved_device)

    class_weights = (
        None
        if pos_weight is None
        else torch.tensor([1.0, float(pos_weight)], device=resolved_device)
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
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
        optimizer.zero_grad()
        logits = model(train_data.x, train_data.edge_index)
        loss = criterion(logits[train_data.train_mask], train_data.y[train_data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        val_probability = _score_time_step_batches(
            model,
            data.num_nodes,
            val_mask,
            val_batches,
        )

        val_pr_auc = float(average_precision_score(y_val, val_probability))

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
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

    return GCNTrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_pr_auc=best_val_pr_auc,
        device=resolved_device,
    )
