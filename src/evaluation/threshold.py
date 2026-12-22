"""
Threshold tuning on the validation set.

A classifier outputs a probability, and a decision threshold turns that
probability into "licit" or "illicit". The default 0.5 is arbitrary. Because
illicit is the minority class (about 11% of training rows), moving the threshold
trades precision against recall in a way that can matter more than the model or
the imbalance treatment.

Everything here uses validation predictions only. The chosen threshold is then
frozen and applied once to test at the final evaluation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are saved, never displayed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import illicit_class_metrics

# Sweep 0.05 to 0.95 in steps of 0.05, which includes the default 0.5.
DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def sweep_thresholds(y_true, y_score, thresholds=None) -> pd.DataFrame:
    """Return precision, recall and F1 for each threshold.

    Rows are indexed by threshold, so ``table["f1_illicit"].idxmax()`` gives the
    threshold with the best F1.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    rows = [
        illicit_class_metrics(y_true, y_score, threshold=float(threshold))
        for threshold in thresholds
    ]
    return pd.DataFrame(rows).set_index("threshold")


def best_threshold(
    y_true,
    y_score,
    *,
    metric: str = "f1_illicit",
    thresholds=None,
) -> float:
    """Return the threshold that maximises ``metric`` on this data.

    Pass validation predictions here. Choosing the threshold on test data would
    leak the answer into model selection.
    """
    table = sweep_thresholds(y_true, y_score, thresholds=thresholds)

    if metric not in table.columns:
        raise KeyError(f"Unknown metric {metric!r}; available: {list(table.columns)}")

    return float(table[metric].idxmax())


def plot_threshold_curves(sweep_table: pd.DataFrame, output_path, *, model_name: str = "model") -> Path:
    """Save precision/recall/F1 versus threshold and return the file path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    best_f1_threshold = float(sweep_table["f1_illicit"].idxmax())

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sweep_table.index, sweep_table["precision_illicit"], label="precision (illicit)")
    ax.plot(sweep_table.index, sweep_table["recall_illicit"], label="recall (illicit)")
    ax.plot(sweep_table.index, sweep_table["f1_illicit"], label="F1 (illicit)")
    ax.axvline(
        best_f1_threshold,
        linestyle="--",
        color="grey",
        label=f"best F1 threshold = {best_f1_threshold:.2f}",
    )
    ax.set_xlabel("decision threshold")
    ax.set_ylabel("score (illicit)")
    ax.set_title(f"{model_name} - validation metrics vs threshold")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    return path
