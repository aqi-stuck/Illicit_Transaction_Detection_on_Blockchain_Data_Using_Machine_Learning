"""Describe and plot previously calculated per-time-step test performance."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "rows",
    "illicit_rows",
    "true_positives",
    "false_positives",
    "false_negatives",
    "precision_illicit",
    "recall_illicit",
    "f1_illicit",
}


def _check_table(table: pd.DataFrame) -> None:
    """Check the per-step data without replacing undefined metric values."""
    if table.empty:
        raise ValueError("Per-step table must not be empty")
    missing = REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"Per-step table is missing columns: {sorted(missing)}")
    if not table.index.is_unique or table.index.hasnans:
        raise ValueError("Time steps must be unique and non-null")
    counts = table[
        ["rows", "illicit_rows", "true_positives", "false_positives", "false_negatives"]
    ]
    if counts.isna().any().any() or (counts < 0).any().any():
        raise ValueError("Counts must be present and non-negative")
    if not (table["true_positives"] + table["false_negatives"] == table["illicit_rows"]).all():
        raise ValueError("True positives and false negatives must equal illicit support")
    if (table["illicit_rows"] + table["false_positives"] > table["rows"]).any():
        raise ValueError("Illicit support and false positives cannot exceed row count")
    for name in ("precision_illicit", "recall_illicit", "f1_illicit"):
        values = table[name].dropna()
        if not values.between(0, 1).all():
            raise ValueError(f"{name} must be between 0 and 1, or undefined")


def summarize_window(table: pd.DataFrame, first_step: int, last_step: int) -> dict:
    """Pool confusion counts over a window, then compute precision/recall/F1.

    This is a micro summary, not an unweighted average of per-step scores.
    """
    _check_table(table)
    if first_step > last_step:
        raise ValueError("first_step must not exceed last_step")
    selected = table.loc[(table.index >= first_step) & (table.index <= last_step)]
    if selected.empty:
        raise ValueError("No time steps in the requested window")

    tp = int(selected["true_positives"].sum())
    fp = int(selected["false_positives"].sum())
    fn = int(selected["false_negatives"].sum())
    return {
        "rows": int(selected["rows"].sum()),
        "illicit_rows": int(selected["illicit_rows"].sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision_illicit": tp / (tp + fp) if tp + fp else np.nan,
        "recall_illicit": tp / (tp + fn) if tp + fn else np.nan,
        "f1_illicit": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
    }


def plot_temporal_performance(
    table: pd.DataFrame,
    output_path,
    *,
    model_name: str,
    threshold: float,
    highlight_step: int = 43,
) -> Path:
    """Plot per-step scores and illicit support for a fixed operating point."""
    _check_table(table)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    table = table.sort_index()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (scores, support) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for column, label in (
        ("precision_illicit", "Precision"),
        ("recall_illicit", "Recall"),
        ("f1_illicit", "F1"),
    ):
        # Matplotlib leaves a gap for NaN rather than treating undefined as zero.
        scores.plot(table.index, table[column], marker="o", label=label)
    scores.set_ylim(-0.05, 1.05)
    scores.set_ylabel("Illicit-class score")
    scores.set_title(f"{model_name} — test performance (threshold {threshold:g})")
    scores.legend()
    scores.grid(alpha=0.25)

    support.bar(table.index, table["true_positives"], label="Illicit caught")
    support.bar(
        table.index,
        table["false_negatives"],
        bottom=table["true_positives"],
        label="Illicit missed",
    )
    support.set_ylabel("Illicit test rows")
    support.set_xlabel("Time step")
    support.set_xticks(table.index)
    support.legend()
    if highlight_step in table.index:
        for ax in (scores, support):
            ax.axvline(highlight_step, color="black", linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
