"""Replay labelled Elliptic test rows to the local prediction API in time order.

This is a simulated batch replay of historical test data, not a live blockchain
feed. Ground-truth labels are retained locally for later monitoring and are
never sent to the API.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_data import FEATURE_COLS, join_features_labels
from src.features.build_features import ALL_FEATURES
from src.features.temporal_split import TEST_STEPS

DEFAULT_DATA_DIR = REPO_ROOT / "elliptic_bitcoin_dataset"
DEFAULT_API_URL = "http://127.0.0.1:8000/predict"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "replay_predictions.csv"


def prepare_test_rows(
    features_df: pd.DataFrame,
    classes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Select labelled test rows and sort chronologically, then by txId.

    Filter feature rows before joining labels to avoid carrying the full
    203,769-node feature matrix through the rest of the replay.
    """
    test_features = features_df[features_df["time_step"].isin(TEST_STEPS)].copy()
    labelled = join_features_labels(test_features, classes_df)
    labelled = labelled[labelled["label_int"].isin([0, 1])].copy()
    labelled = labelled.sort_values(
        ["time_step", "txId"], kind="mergesort"
    ).reset_index(drop=True)

    if labelled.empty:
        raise ValueError("No labelled rows found in test steps 35-49")
    if not set(labelled["time_step"].unique()).issubset(TEST_STEPS):
        raise AssertionError("Replay rows contain a non-test time step")
    if labelled[ALL_FEATURES].isna().any().any():
        raise ValueError("Test feature rows contain missing values")
    return labelled


def load_test_rows(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load only the feature and label files needed for the labelled test set."""
    data_dir = Path(data_dir)
    features_df = pd.read_csv(
        data_dir / "elliptic_txs_features.csv",
        header=None,
        names=FEATURE_COLS,
    )
    classes_df = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    return prepare_test_rows(features_df, classes_df)


def send_prediction(
    api_url: str,
    feature_values: dict[str, float],
    *,
    timeout: float = 10.0,
) -> dict:
    """POST only feature values and parse the API's JSON prediction response."""
    body = json.dumps({"features": feature_values}).encode("utf-8")
    request = Request(
        api_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def replay_rows(
    rows: pd.DataFrame,
    *,
    api_url: str = DEFAULT_API_URL,
    delay_seconds: float = 0.0,
    timeout: float = 10.0,
    limit: int | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> pd.DataFrame:
    """Send rows in chronological order and keep responses with local labels."""
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative")
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    replay = rows
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        replay = replay.head(limit)
    if replay.empty:
        raise ValueError("There are no rows to replay")
    if not replay["time_step"].is_monotonic_increasing:
        raise ValueError("Rows must be sorted by time_step before replay")

    results = []
    total = len(replay)
    for position, (_, row) in enumerate(replay.iterrows(), start=1):
        feature_values = {
            name: float(row[name])
            for name in ALL_FEATURES
        }
        if not np.isfinite(list(feature_values.values())).all():
            raise ValueError(f"Non-finite feature value for txId {row['txId']}")

        started = time.perf_counter()
        prediction = send_prediction(
            api_url,
            feature_values,
            timeout=timeout,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0

        results.append(
            {
                "txId": str(row["txId"]),
                "time_step": int(row["time_step"]),
                "true_label": int(row["label_int"]),
                "predicted_label": int(prediction["predicted_label"]),
                "illicit_probability": float(prediction["illicit_probability"]),
                "threshold": float(prediction["threshold"]),
                "model_name": str(prediction["model_name"]),
                "latency_ms": latency_ms,
            }
        )

        if progress is not None:
            progress(position, total, int(row["time_step"]))
        if delay_seconds and position < total:
            time.sleep(delay_seconds)

    return pd.DataFrame(results)


def _progress(position: int, total: int, time_step: int) -> None:
    """Print a compact progress line on time-step changes and at completion."""
    if position == 1 or position == total:
        print(f"Replayed {position:,}/{total:,} transactions (step {time_step})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay Elliptic test steps 35-49 to a running local API."
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=0.0,
        help="Optional pause between requests to simulate a slower stream.",
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional small smoke-test limit; omit to replay every labelled test row.",
    )
    args = parser.parse_args()

    rows = load_test_rows(args.data_dir)
    print(
        f"Loaded {len(rows):,} labelled test rows from steps "
        f"{rows['time_step'].min()}-{rows['time_step'].max()}."
    )
    results = replay_rows(
        rows,
        api_url=args.api_url,
        delay_seconds=args.delay_seconds,
        timeout=args.timeout,
        limit=args.limit,
        progress=_progress,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Saved {len(results):,} API responses to {args.output}")
    print("Replay is simulated historical streaming; labels were not sent to the API.")


if __name__ == "__main__":
    main()
