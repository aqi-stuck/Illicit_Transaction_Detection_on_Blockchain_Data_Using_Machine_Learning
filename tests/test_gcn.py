"""Tests for the PyTorch Geometric GCN trainer."""

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from src.models.gcn import GCN, graph_through_step, predict_by_time_step, train_gcn


def _tiny_graph(seed: int = 0) -> Data:
    """A 40-node graph with a learnable signal and a few isolated nodes."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(40, 6, generator=generator)

    # Illicit nodes (label 1) have a shifted first feature.
    y = torch.tensor([0] * 30 + [1] * 10, dtype=torch.long)
    x[y == 1, 0] += 3.0

    sources = torch.arange(0, 36, dtype=torch.long)
    targets = torch.arange(4, 40, dtype=torch.long)
    edge_index = torch.stack(
        [torch.cat([sources, targets]), torch.cat([targets, sources])]
    )

    train_mask = torch.zeros(40, dtype=torch.bool)
    train_mask[:20] = True
    train_mask[30:34] = True
    val_mask = torch.zeros(40, dtype=torch.bool)
    val_mask[20:24] = True
    val_mask[34:38] = True
    test_mask = torch.zeros(40, dtype=torch.bool)
    test_mask[24:30] = True
    test_mask[38:] = True
    time_step = torch.full((40,), 10, dtype=torch.long)
    time_step[val_mask] = 33
    time_step[test_mask] = 40

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        time_step=time_step,
    )


def test_gcn_forward_returns_one_logit_vector_per_node():
    model = GCN(n_features=6, hidden_channels=8)
    data = _tiny_graph()

    logits = model(data.x, data.edge_index)

    assert logits.shape == (40, 2)


def test_train_gcn_returns_probabilities_and_history():
    data = _tiny_graph()

    result = train_gcn(
        data,
        hidden_channels=8,
        dropout=0.0,
        max_epochs=6,
        patience=3,
        random_state=0,
    )

    probabilities = result.predict_proba(data)

    assert probabilities.shape == (40, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert 1 <= len(result.history) <= 6
    assert 1 <= result.best_epoch <= len(result.history)
    assert result.history[0]["epoch"] == 1


def test_train_gcn_accepts_positive_class_weight():
    data = _tiny_graph()

    result = train_gcn(
        data,
        hidden_channels=8,
        dropout=0.0,
        max_epochs=4,
        patience=2,
        pos_weight=3.0,
        random_state=0,
    )

    assert result.predict_proba(data).shape == (40, 2)


def test_temporal_snapshot_removes_future_nodes_and_their_edges():
    data = _tiny_graph()
    train = graph_through_step(data, 31)
    validation = graph_through_step(data, 34)
    assert train.num_nodes == 24
    assert validation.num_nodes == 32
    assert (train.time_step <= 31).all()
    assert (validation.time_step <= 34).all()
    assert train.edge_index.numel() == 0 or train.edge_index.max() < train.num_nodes
    assert not train.val_mask.any()
    assert not validation.test_mask.any()


def test_future_features_do_not_affect_training_or_validation():
    data = _tiny_graph()
    changed = data.clone()
    changed.x[changed.test_mask] += 10000
    kwargs = dict(hidden_channels=4, dropout=0.0, max_epochs=2, patience=2, random_state=1)
    original = train_gcn(data, **kwargs)
    modified = train_gcn(changed, **kwargs)
    assert original.history == modified.history
    for name, value in original.model.state_dict().items():
        torch.testing.assert_close(value, modified.model.state_dict()[name])


def test_training_validates_each_time_step_without_later_validation_nodes(monkeypatch):
    from src.models import gcn as gcn_module

    data = _tiny_graph()
    data.time_step[20:24] = 32
    data.time_step[34:36] = 33
    data.time_step[36:38] = 34
    visited_steps = []
    build_snapshot = gcn_module.graph_through_step

    def record_snapshot(graph, last_step):
        snapshot = build_snapshot(graph, last_step)
        visited_steps.append((last_step, int(snapshot.time_step.max())))
        return snapshot

    monkeypatch.setattr(gcn_module, "graph_through_step", record_snapshot)
    train_gcn(
        data,
        hidden_channels=4,
        dropout=0.0,
        max_epochs=2,
        patience=1,
        random_state=0,
    )

    assert visited_steps.count((31, 10)) == 1
    assert all(visited_steps.count((step, step)) == 1 for step in (32, 33, 34))


def test_training_rejects_validation_without_both_classes():
    data = _tiny_graph()
    data.y[data.val_mask] = 0
    with pytest.raises(ValueError, match="both binary classes"):
        train_gcn(data, max_epochs=1)


def test_step_predictions_exclude_later_features_and_keep_node_order():
    data = _tiny_graph()
    # Use two distinct test steps, including nodes that are connected to each other.
    data.time_step[24:30] = 35
    data.time_step[38:] = 40
    result = train_gcn(data, hidden_channels=4, dropout=0, max_epochs=1, random_state=3)
    scores = predict_by_time_step(result, data, data.test_mask)
    snapshot = graph_through_step(data, 35)
    expected = result.predict_proba(snapshot)[snapshot.test_mask, 1]
    np.testing.assert_allclose(scores[:6], expected)
    changed = data.clone()
    changed.x[changed.time_step == 40] += 1000
    changed_scores = predict_by_time_step(result, changed, changed.test_mask)
    np.testing.assert_allclose(scores[:6], changed_scores[:6])
    assert scores.shape == (8,)


def test_step_predictions_reject_bad_masks():
    data = _tiny_graph()
    result = train_gcn(data, hidden_channels=4, max_epochs=1)
    with pytest.raises(ValueError, match="one entry per node"):
        predict_by_time_step(result, data, [True])
    with pytest.raises(ValueError, match="at least one"):
        predict_by_time_step(result, data, torch.zeros(40, dtype=torch.bool))
