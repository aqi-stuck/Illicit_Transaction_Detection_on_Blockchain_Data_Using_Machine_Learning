"""Create a disposable synthetic bundle for the CI Docker-image check.

This model is not trained on Elliptic data and must never be deployed or used
for project results. The real frozen artifact remains a local generated file.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.build_features import ALL_FEATURES
from src.models.boosting import train_xgboost
from src.models.freeze import make_frozen_bundle, save_frozen_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Path for this CI-only bundle")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    values = rng.normal(size=(100, len(ALL_FEATURES)))
    features = pd.DataFrame(values, columns=ALL_FEATURES)
    labels = (features["feat_1"] > 0).astype("int64")
    model = train_xgboost(
        features,
        labels,
        n_estimators=4,
        max_depth=2,
        random_state=42,
        n_jobs=1,
    )
    bundle = make_frozen_bundle(
        model,
        feature_names=ALL_FEATURES,
        threshold=0.55,
        metadata={
            "model": "ci_placeholder",
            "ci_only": True,
            "dataset": "synthetic",
        },
    )
    output = save_frozen_bundle(bundle, Path(args.output))
    print(f"Wrote synthetic CI-only model bundle to {output}")


if __name__ == "__main__":
    main()
