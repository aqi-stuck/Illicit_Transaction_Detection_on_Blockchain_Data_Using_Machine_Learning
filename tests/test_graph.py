"""Tests for the Elliptic PyG graph builder."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.features.build_features import ALL_FEATURES
from src.graph.build_graph import (
    build_edge_index,
    build_elliptic_graph,
    build_node_index,
    temporal_masks,
)


def _node_table(rows):
    """rows: list of (txId, time_step, label_int)."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rows, columns=["txId", "time_step", "label_int"])
    features = pd.DataFrame(
        rng.normal(size=(len(rows), len(ALL_FEATURES))),
        columns=ALL_FEATURES,
    )
    return pd.concat([table, features], axis=1)


def _graph_inputs(table, edge_pairs):
    features_df = table[["txId", "time_step", *ALL_FEATURES]]
    classes_df = table[["txId", "label_int"]].copy()
    classes_df["label"] = classes_df["label_int"].map({0: "2", 1: "1", -1: "unknown"})
    edges_df = pd.DataFrame(edge_pairs, columns=["txId1", "txId2"])
    return features_df, classes_df.drop(columns="label_int"), edges_df


def test_node_index_uses_row_positions():
    index = build_node_index(["a", "b", "c"])

    assert index.tolist() == [0, 1, 2]
    assert list(index.index) == ["a", "b", "c"]


def test_node_index_rejects_duplicates():
    with pytest.raises(ValueError, match="Duplicate"):
        build_node_index(["a", "a"])


def test_edge_index_maps_ids_in_order():
    index = build_node_index(["a", "b", "c"])

    edge_index = build_edge_index(
        pd.DataFrame({"txId1": ["a", "b"], "txId2": ["b", "c"]}),
        index,
        undirected=False,
    )

    assert edge_index.tolist() == [[0, 1], [1, 2]]
    assert edge_index.dtype == torch.long


def test_edge_index_rejects_unknown_endpoint():
    index = build_node_index(["a", "b"])

    with pytest.raises(ValueError, match="not in the node list"):
        build_edge_index(
            pd.DataFrame({"txId1": ["a"], "txId2": ["missing"]}),
            index,
            undirected=False,
        )


def test_undirected_edge_index_adds_reverse_edges():
    index = build_node_index(["a", "b", "c"])

    edge_index = build_edge_index(
        pd.DataFrame({"txId1": ["a"], "txId2": ["b"]}),
        index,
        undirected=True,
        num_nodes=3,
    )

    assert edge_index.shape == (2, 2)
    assert {(int(s), int(t)) for s, t in edge_index.t().tolist()} == {(0, 1), (1, 0)}


def test_masks_follow_temporal_steps_and_skip_unknown_nodes():
    table = _node_table(
        [
            ("a", 1, 1),
            ("b", 31, 0),
            ("c", 32, 1),
            ("d", 34, 0),
            ("e", 35, 1),
            ("f", 49, 1),
            ("g", 10, -1),
        ]
    )

    masks = temporal_masks(table)

    assert masks["train_mask"].tolist() == [True, True, False, False, False, False, False]
    assert masks["val_mask"].tolist() == [False, False, True, True, False, False, False]
    assert masks["test_mask"].tolist() == [False, False, False, False, True, True, False]
    assert masks["train_mask"].dtype == torch.bool


def test_build_graph_shapes_labels_and_scaling():
    table = _node_table(
        [
            ("a", 1, 1),
            ("b", 5, 0),
            ("c", 20, 1),
            ("d", 33, 0),
            ("e", 40, 1),
            ("f", 45, -1),
        ]
    )
    features_df, classes_df, edges_df = _graph_inputs(
        table,
        [("a", "b"), ("b", "c"), ("d", "e")],
    )

    graph = build_elliptic_graph(features_df, classes_df, edges_df)

    data = graph.data
    assert data.x.shape == (6, len(ALL_FEATURES))
    assert data.y.tolist() == [1, 0, 1, 0, 1, -1]
    assert data.time_step.tolist() == [1, 5, 20, 33, 40, 45]
    assert data.train_mask.tolist() == [True, True, True, False, False, False]
    assert data.val_mask.tolist() == [False, False, False, True, False, False]
    assert data.test_mask.tolist() == [False, False, False, False, True, False]

    # Training nodes are standardised to mean 0 and unit variance.
    train_x = data.x[data.train_mask].numpy()
    np.testing.assert_allclose(train_x.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(train_x.std(axis=0), 1.0, atol=1e-4)

    # Both directions of each of the 3 edges are present.
    assert data.edge_index.shape == (2, 6)
    assert graph.stats["nodes"] == 6
    assert graph.stats["labelled_nodes"] == 5
    assert graph.stats["unknown_nodes"] == 1


def test_scaler_ignores_validation_values():
    table = _node_table([("a", 1, 1), ("b", 2, 0), ("c", 33, 1)])
    features_df, classes_df, edges_df = _graph_inputs(table, [("a", "b")])
    baseline = build_elliptic_graph(features_df, classes_df, edges_df)

    changed = table.copy()
    changed.loc[changed["txId"] == "c", ALL_FEATURES] *= 1000
    features_changed, classes_changed, edges_changed = _graph_inputs(changed, [("a", "b")])
    perturbed = build_elliptic_graph(features_changed, classes_changed, edges_changed)

    np.testing.assert_allclose(baseline.scaler.mean_, perturbed.scaler.mean_)


def test_non_finite_features_are_rejected():
    table = _node_table([("a", 1, 1), ("b", 2, 0)])
    table.loc[0, "feat_1"] = np.nan
    features_df, classes_df, edges_df = _graph_inputs(table, [("a", "b")])

    with pytest.raises(ValueError, match="missing or infinite"):
        build_elliptic_graph(features_df, classes_df, edges_df)
