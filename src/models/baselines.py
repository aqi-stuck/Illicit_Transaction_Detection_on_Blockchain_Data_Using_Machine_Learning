"""
Baseline estimators used by the Week 3 experiments.

Random Forest is added in its own checklist step. Logistic Regression here is
unweighted so later experiments can compare class-weighting and other
imbalance treatments without changing the baseline definition.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def train_logistic_regression(
    X_train_scaled,
    y_train,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """Fit an unweighted Logistic Regression baseline on scaled training data.

    Parameters
    ----------
    X_train_scaled:
        Scaled training feature matrix. Fit its scaler on training rows only.
    y_train:
        Binary target values (0 = licit, 1 = illicit).
    C:
        Inverse regularization strength passed to scikit-learn.
    max_iter:
        Maximum solver iterations.
    random_state:
        Seed for estimator reproducibility.

    Returns
    -------
    LogisticRegression
        The fitted estimator. This function intentionally does not inspect
        validation or test data.
    """
    model = LogisticRegression(
        C=C,
        class_weight=None,
        max_iter=max_iter,
        random_state=random_state,
        solver="lbfgs",
    )
    return model.fit(X_train_scaled, y_train)


def train_random_forest(
    X_train,
    y_train,
    *,
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    class_weight=None,
    n_jobs: int = -1,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Fit an unweighted Random Forest baseline on raw training features."""
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=n_jobs,
        random_state=random_state,
    )
    return model.fit(X_train, y_train)
