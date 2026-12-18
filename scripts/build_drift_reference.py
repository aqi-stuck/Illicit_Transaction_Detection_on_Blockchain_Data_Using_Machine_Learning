"""Build the compact training-distribution summary used by the drift gauge.

Run once after the temporal split is fixed:

    python scripts/build_drift_reference.py

The output, ``configs/drift_reference.json``, stores quantile bin edges and
reference proportions for every feature. The API loads it at startup and
compares the rolling window of live requests with this training snapshot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_data import FEATURE_COLS
from src.features.build_features import ALL_FEATURES
from src.features.temporal_split import TRAIN_STEPS
from src.monitoring.drift import build_drift_reference, save_drift_reference

DEFAULT_DATA_DIR = REPO_ROOT / "elliptic_bitcoin_dataset"
DEFAULT_OUTPUT = REPO_ROOT / "configs" / "drift_reference.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarise the training-period feature distribution for PSI drift."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()

    features = pd.read_csv(
        args.data_dir / "elliptic_txs_features.csv",
        header=None,
        names=FEATURE_COLS,
    )
    training_rows = features[features["time_step"].isin(TRAIN_STEPS)]
    if training_rows.empty:
        raise ValueError("No training rows found in steps 1-31")

    reference = build_drift_reference(
        training_rows[ALL_FEATURES],
        bins=args.bins,
        metadata={
            "source": "Elliptic training steps 1-31 (all transactions)",
            "rows": int(len(training_rows)),
            "time_steps": [int(min(TRAIN_STEPS)), int(max(TRAIN_STEPS))],
        },
    )
    path = save_drift_reference(reference, args.output)
    print(
        f"Wrote drift reference for {len(reference['feature_names'])} features "
        f"from {len(training_rows):,} training rows to {path}"
    )


if __name__ == "__main__":
    main()
