"""
src/data/load_data.py
---------------------
Load and join the Elliptic Bitcoin dataset files.

Elliptic CSV layout
-------------------
elliptic_txs_features.csv  — no header; 167 columns
    col 0        : txId
    col 1        : time_step  (1–49)
    cols 2–166   : feat_1 … feat_165
        feat_1  – feat_94  : local transaction features
        feat_95 – feat_165 : aggregated 1-hop neighbourhood features

elliptic_txs_classes.csv   — header: txId, class
    class values : '1' = illicit | '2' = licit | 'unknown' = unlabelled

elliptic_txs_edgelist.csv  — header: txId1, txId2  (directed edges)
"""

from pathlib import Path
import pandas as pd

# ── constants ─────────────────────────────────────────────────────────────────
N_FEATURES = 165          # feat_1 … feat_165
FEATURE_COLS = ["txId", "time_step"] + [f"feat_{i}" for i in range(1, N_FEATURES + 1)]

LABEL_MAP = {"1": 1, "2": 0, "unknown": -1}
# 1 = illicit | 0 = licit | -1 = unknown (kept for GCN; excluded from supervised models)


# ── loaders ───────────────────────────────────────────────────────────────────
def load_raw(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (features_df, classes_df, edges_df) from *data_dir*."""
    data_dir = Path(data_dir)
    features_df = pd.read_csv(data_dir / "elliptic_txs_features.csv",
                               header=None, names=FEATURE_COLS)
    classes_df  = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    edges_df    = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    return features_df, classes_df, edges_df


def join_features_labels(features_df: pd.DataFrame,
                         classes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join features onto classes on txId.

    Returns a DataFrame with columns:
        txId, time_step, feat_1 … feat_165, label (str), label_int (int)
    """
    df = features_df.merge(classes_df.rename(columns={"class": "label"}),
                            on="txId", how="left")

    # fill NaN labels — rows whose txId is absent from classes_df
    df["label"] = df["label"].fillna("unknown")

    # add label_int in one concat instead of a column insert, which keeps the
    # 167-column frame from fragmenting and avoids a pandas PerformanceWarning
    label_int = df["label"].map(LABEL_MAP).rename("label_int")
    return pd.concat([df, label_int], axis=1)


def split_labelled(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into labelled (licit/illicit) and unknown nodes."""
    labelled = df[df["label_int"] != -1].copy()
    unknown  = df[df["label_int"] == -1].copy()
    return labelled, unknown
