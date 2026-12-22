"""
Imbalance treatments used by the Week 5 experiments.

About 9.8% of labelled transactions are illicit, so the majority (licit) class
dominates. Three options are compared:

* no treatment - keep the natural class frequencies;
* class weighting - give the illicit class a larger loss weight;
* SMOTE - create synthetic illicit rows by interpolating between existing ones.

SMOTE must only ever see training rows. Interpolating from validation or test
rows would leak information into training and inflate the scores.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE


def positive_class_weight(y_train) -> float:
    """Return the negative-to-positive ratio used by ``scale_pos_weight``.

    For example, 3 licit rows per illicit row gives a weight of 3.0, which tells
    the model that missing an illicit row costs three times as much as missing a
    licit one.
    """
    labels = np.asarray(y_train).ravel()
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())

    if positives == 0:
        raise ValueError("Cannot compute a class weight without any illicit rows")
    return negatives / positives


def apply_smote(
    X_train,
    y_train,
    *,
    random_state: int = 42,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return SMOTE-resampled training features and labels.

    Pass training rows only. The returned frames keep the input column names and
    the target name, so downstream code can use them unchanged.
    """
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame so column names survive")

    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    with warnings.catch_warnings():
        # joblib prints a harmless warning when it cannot read physical core
        # counts on some Windows hosts; silence just that message.
        warnings.filterwarnings(
            "ignore",
            message=".*Could not find the number of physical cores.*",
            category=UserWarning,
        )
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    return (
        pd.DataFrame(X_resampled, columns=X_train.columns),
        pd.Series(y_resampled, name=getattr(y_train, "name", "label")),
    )
