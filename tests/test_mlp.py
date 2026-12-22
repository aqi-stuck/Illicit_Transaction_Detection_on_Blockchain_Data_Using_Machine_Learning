"""Tests for the PyTorch MLP trainer."""

import numpy as np
import pandas as pd
import torch

from src.models.mlp import MLP, train_mlp


def _small_dataset(rows: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    y = pd.Series((X["a"] + X["b"] > 0).astype(int))
    return X, y


def test_mlp_forward_returns_one_logit_per_row():
    model = MLP(n_features=4, hidden_sizes=(8, 4))

    output = model(torch.randn(16, 4))

    assert output.shape == (16,)


def test_train_mlp_returns_probabilities_and_history():
    X, y = _small_dataset()
    X_train, X_val = X.iloc[:90], X.iloc[90:]
    y_train, y_val = y.iloc[:90], y.iloc[90:]

    result = train_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        hidden_sizes=(16, 8),
        batch_size=32,
        max_epochs=8,
        patience=3,
        random_state=0,
    )

    probabilities = result.predict_proba(X_val)

    assert probabilities.shape == (len(X_val), 2)
    # Rows are proper two-class probabilities.
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert 1 <= len(result.history) <= 8
    assert 1 <= result.best_epoch <= len(result.history)


def test_train_mlp_accepts_positive_class_weight():
    X, y = _small_dataset()
    X_train, X_val = X.iloc[:90], X.iloc[90:]
    y_train, y_val = y.iloc[:90], y.iloc[90:]

    result = train_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        hidden_sizes=(8,),
        batch_size=32,
        max_epochs=5,
        patience=2,
        pos_weight=3.0,
        random_state=0,
    )

    assert result.predict_proba(X_val).shape == (len(X_val), 2)
