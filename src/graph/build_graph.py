"""
Build the Elliptic transaction graph for the Week 6 GCN.

The dataset is a graph of Bitcoin transactions:

* nodes   : 203,769 transactions, each with 165 features
* edges   : 234,355 directed flows, txId1 -> txId2
* labels  : 46,564 labelled nodes (licit/illicit), 157,205 unknown

This module turns those CSVs into a PyTorch Geometric ``Data`` object with:

* ``x``             : standardised node features, shape (nodes, 165)
* ``edge_index``    : edge list, shape (2, edges)
* ``y``             : 0 = licit, 1 = illicit, -1 = unknown
* ``train_mask`` / ``val_mask`` / ``test_mask``
                     only labelled nodes, split by time step (1-31 / 32-34 / 35-49)
* ``time_step``     : the step of each node, kept for per-step analysis later

Unknown nodes stay in the graph but are never included in supervised masks.
The complete graph contains future nodes, so masks alone cannot prevent future
features leaking through message passing. Build time-bounded snapshots before
training or evaluation.

The feature scaler is fitted on labelled training nodes only, matching the
train-only scaling rule used by the tabular models.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from src.data.load_data import join_features_labels, load_raw
from src.features.build_features import ALL_FEATURES
from src.features.temporal_split import TEST_STEPS, TRAIN_STEPS, VAL_STEPS

UNKNOWN_LABEL = -1


@dataclass
class EllipticGraph:
    """The graph plus the pieces needed to reuse it later."""

    data: Data
    node_index: pd.Series
    scaler: StandardScaler
    stats: dict


def build_node_index(tx_ids) -> pd.Series:
    """Map each transaction id to its row position (0-based).

    Node order follows the features file, so position ``i`` always refers to
    the same transaction. PyG needs those integer positions in ``edge_index``.
    """
    ids = pd.Index(pd.Series(tx_ids).astype(str))

    if ids.has_duplicates:
        duplicates = ids[ids.duplicated()].unique()[:5].tolist()
        raise ValueError(f"Duplicate txIds found, for example: {duplicates}")

    return pd.Series(np.arange(len(ids)), index=ids, name="node_index")


def build_edge_index(
    edges_df: pd.DataFrame,
    node_index: pd.Series,
    *,
    undirected: bool = True,
    num_nodes: int | None = None,
) -> torch.Tensor:
    """Translate txId edges into a ``(2, E)`` tensor of node positions.

    Parameters
    ----------
    edges_df:
        Rows with ``txId1`` and ``txId2`` columns.
    node_index:
        Mapping from txId to position, as returned by :func:`build_node_index`.
    undirected:
        The Elliptic edge list is directed. GCN message passing is usually run
        on the symmetric graph, so by default each edge is also added in the
        reverse direction. Set ``False`` to keep the raw flows.
    num_nodes:
        Node count, used when making the graph undirected.
    """
    sources = edges_df["txId1"].astype(str)
    targets = edges_df["txId2"].astype(str)

    known_ids = node_index.index
    unknown_endpoints = pd.concat([sources, targets])
    unknown_endpoints = unknown_endpoints[~unknown_endpoints.isin(known_ids)]

    if len(unknown_endpoints):
        examples = unknown_endpoints.unique()[:5].tolist()
        raise ValueError(
            f"{unknown_endpoints.nunique()} edge endpoints are not in the node list, "
            f"for example: {examples}"
        )

    source_positions = node_index.reindex(sources).to_numpy(dtype=np.int64)
    target_positions = node_index.reindex(targets).to_numpy(dtype=np.int64)

    edge_index = torch.as_tensor(
        np.vstack([source_positions, target_positions]),
        dtype=torch.long,
    )

    if undirected:
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)

    return edge_index


def temporal_masks(node_table: pd.DataFrame) -> dict[str, torch.Tensor]:
    """Return boolean train/validation/test masks from the time steps.

    Only labelled nodes belong to a mask. The three sets are checked to be
    disjoint, so a node can never be in training and evaluation at once.
    """
    steps = node_table["time_step"]
    labelled = node_table["label_int"] != UNKNOWN_LABEL

    masks = {
        "train_mask": labelled & steps.isin(TRAIN_STEPS),
        "val_mask": labelled & steps.isin(VAL_STEPS),
        "test_mask": labelled & steps.isin(TEST_STEPS),
    }

    train = set(np.flatnonzero(masks["train_mask"].to_numpy()))
    val = set(np.flatnonzero(masks["val_mask"].to_numpy()))
    test = set(np.flatnonzero(masks["test_mask"].to_numpy()))

    for name, overlap in (
        ("train/val", train & val),
        ("train/test", train & test),
        ("val/test", val & test),
    ):
        if overlap:
            raise AssertionError(f"{name} masks overlap on {len(overlap)} nodes")

    return {
        name: torch.as_tensor(values.to_numpy(), dtype=torch.bool)
        for name, values in masks.items()
    }


def build_elliptic_graph(
    features_df: pd.DataFrame,
    classes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    *,
    undirected: bool = True,
    feature_cols: list[str] | None = None,
) -> EllipticGraph:
    """Build the node feature matrix, edges, labels and masks.

    The returned object keeps the scaler alongside the graph, so the same
    transformation can be applied to any later node set.
    """
    node_table = join_features_labels(features_df, classes_df)
    feature_cols = list(feature_cols or ALL_FEATURES)
    masks = temporal_masks(node_table)
    node_index = build_node_index(node_table["txId"])

    raw_features = node_table[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(raw_features).all():
        raise ValueError("Node features contain missing or infinite values")

    # Fit scaling on labelled training nodes only; validation and test nodes
    # must not influence the transformation.
    scaler = StandardScaler()
    scaler.fit(raw_features[masks["train_mask"].numpy()])

    x = torch.as_tensor(scaler.transform(raw_features), dtype=torch.float32)
    y = torch.as_tensor(node_table["label_int"].to_numpy(dtype=np.int64), dtype=torch.long)
    time_step = torch.as_tensor(
        node_table["time_step"].to_numpy(dtype=np.int64), dtype=torch.long
    )

    edge_index = build_edge_index(
        edges_df,
        node_index,
        undirected=undirected,
        num_nodes=len(node_table),
    )

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        time_step=time_step,
        **masks,
    )

    stats = {
        "nodes": len(node_table),
        "edges_before_direction": len(edges_df),
        "edges_in_graph": int(edge_index.shape[1]),
        "undirected": undirected,
        "features": len(feature_cols),
        "labelled_nodes": int((node_table["label_int"] != UNKNOWN_LABEL).sum()),
        "unknown_nodes": int((node_table["label_int"] == UNKNOWN_LABEL).sum()),
        "train_nodes": int(masks["train_mask"].sum()),
        "validation_nodes": int(masks["val_mask"].sum()),
        "test_nodes": int(masks["test_mask"].sum()),
    }

    return EllipticGraph(
        data=data,
        node_index=node_index,
        scaler=scaler,
        stats=stats,
    )


def load_elliptic_graph(
    data_dir: str | Path,
    *,
    undirected: bool = True,
) -> EllipticGraph:
    """Load the raw Elliptic CSVs and build the graph in one call."""
    features_df, classes_df, edges_df = load_raw(Path(data_dir))
    return build_elliptic_graph(
        features_df,
        classes_df,
        edges_df,
        undirected=undirected,
    )
