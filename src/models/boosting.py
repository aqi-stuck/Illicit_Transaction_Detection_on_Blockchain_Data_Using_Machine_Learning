"""
Gradient-boosted tree models used by the Week 4 experiments.

Boosting grows trees one at a time: each new tree is fitted to the errors the
current ensemble still makes. XGBoost is the model reported in the Elliptic
benchmark (Weber et al. 2019), so it is the natural next step after the Week 3
baselines. LightGBM is added in its own checklist step.

Trees split on feature thresholds, so the raw (unscaled) feature matrix is used
throughout, exactly as for Random Forest.
"""

from __future__ import annotations

import lightgbm as lgb
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


def train_xgboost(
    X_train,
    y_train,
    *,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    scale_pos_weight: float = 1.0,
    eval_set=None,
    early_stopping_rounds: int | None = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Fit an XGBoost classifier on raw training features.

    Parameters
    ----------
    X_train:
        Raw training feature matrix (no scaling needed for tree models).
    y_train:
        Binary target values (0 = licit, 1 = illicit).
    n_estimators:
        Maximum number of boosting rounds (trees).
    max_depth:
        Maximum depth of each tree. Boosting controls overfitting mainly through
        the number of rounds and the learning rate, not only this depth.
    learning_rate:
        Shrinkage applied to each tree. Smaller values need more rounds.
    subsample:
        Fraction of training rows sampled for each tree (stochastic boosting).
    colsample_bytree:
        Fraction of features sampled for each tree.
    scale_pos_weight:
        Weight given to the positive (illicit) class. The default 1.0 keeps the
        model unweighted, matching the Week 3 baselines; Week 5 compares this
        with resampling-based treatments.
    eval_set:
        Optional list such as ``[(X_val, y_val)]`` used to watch validation
        performance. It must come from the validation steps, never from test.
    early_stopping_rounds:
        Stop when the validation metric does not improve for this many rounds.
        Requires ``eval_set``.
    random_state:
        Seed for reproducibility.
    n_jobs:
        Number of CPU threads; -1 uses all available cores.

    Returns
    -------
    XGBClassifier
        The fitted estimator.
    """
    if early_stopping_rounds is not None and eval_set is None:
        raise ValueError(
            "early_stopping_rounds requires eval_set, for example "
            "eval_set=[(X_val, y_val)]"
        )

    model = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        early_stopping_rounds=early_stopping_rounds,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    fit_kwargs = {"verbose": False}
    if eval_set is not None:
        fit_kwargs["eval_set"] = eval_set

    return model.fit(X_train, y_train, **fit_kwargs)


def train_lightgbm(
    X_train,
    y_train,
    *,
    n_estimators: int = 500,
    num_leaves: int = 31,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    scale_pos_weight: float = 1.0,
    eval_set=None,
    early_stopping_rounds: int | None = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> LGBMClassifier:
    """Fit a LightGBM classifier on raw training features.

    LightGBM also builds trees sequentially, but it grows them leaf-wise: at
    each step it splits the leaf that reduces the loss the most. This is faster
    than level-wise growth on wide feature matrices, at the cost of needing the
    leaf count controlled (``num_leaves``) to avoid overfitting.

    Parameters
    ----------
    X_train:
        Raw training feature matrix (no scaling needed for tree models).
    y_train:
        Binary target values (0 = licit, 1 = illicit).
    n_estimators:
        Maximum number of boosting rounds (trees).
    num_leaves:
        Maximum leaves per tree. The main complexity control for leaf-wise growth.
    learning_rate:
        Shrinkage applied to each tree. Smaller values need more rounds.
    subsample:
        Row sampling fraction per round, mapped to ``bagging_fraction``.
    colsample_bytree:
        Feature sampling fraction per tree, mapped to ``feature_fraction``.
    scale_pos_weight:
        Weight given to the positive (illicit) class. The default 1.0 keeps the
        model unweighted, matching the Week 3 baselines and XGBoost here.
    eval_set:
        Optional list such as ``[(X_val, y_val)]`` used for early stopping. It
        must come from the validation steps, never from test.
    early_stopping_rounds:
        Stop when the validation metric does not improve for this many rounds.
        Requires ``eval_set``.
    random_state:
        Seed for reproducibility.
    n_jobs:
        Number of CPU threads; -1 uses all available cores.

    Returns
    -------
    LGBMClassifier
        The fitted estimator.
    """
    if early_stopping_rounds is not None and eval_set is None:
        raise ValueError(
            "early_stopping_rounds requires eval_set, for example "
            "eval_set=[(X_val, y_val)]"
        )

    model = LGBMClassifier(
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        bagging_fraction=subsample,
        bagging_freq=1,
        feature_fraction=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        objective="binary",
        metric="average_precision",
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=-1,
    )

    fit_kwargs = {}
    if eval_set is not None:
        fit_kwargs["eval_set"] = eval_set
    if early_stopping_rounds is not None:
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(early_stopping_rounds, verbose=False)
        ]

    return model.fit(X_train, y_train, **fit_kwargs)
