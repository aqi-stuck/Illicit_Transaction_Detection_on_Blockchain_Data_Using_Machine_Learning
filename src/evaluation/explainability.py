"""SHAP explanations for a fitted XGBoost classifier.

Tree SHAP explains the model's raw margin (log-odds for binary XGBoost), not
the probability or the decision threshold. Feature attributions describe this
model and the chosen sample; they do not establish causal effects.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def explain_xgboost(model, features: pd.DataFrame) -> shap.Explanation:
    """Explain rows in model feature order, checking against the fitted model.

    TreeExplainer respects XGBoost's best iteration after early stopping. The
    additivity check catches a mismatch between the explained trees and those
    used by the classifier's prediction method.
    """
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise ValueError("features must be a non-empty pandas DataFrame")
    expected = model.get_booster().feature_names
    if expected is not None and list(features.columns) != expected:
        raise ValueError("Feature names and order must match the fitted model")

    explainer = shap.TreeExplainer(model, model_output="raw")
    explanation = explainer(features)
    if explanation.values.shape != features.shape:
        raise ValueError("Expected one SHAP value per row and feature")
    margins = model.predict(features, output_margin=True)
    reconstructed = np.asarray(explanation.base_values) + explanation.values.sum(axis=1)
    if not np.allclose(reconstructed, margins, atol=1e-4, rtol=1e-5):
        raise ValueError("SHAP values do not add up to the model's raw margins")
    return explanation


def feature_importance(explanation: shap.Explanation) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value over the explained rows."""
    if explanation.values.ndim != 2 or not explanation.feature_names:
        raise ValueError("Expected a two-dimensional explanation with feature names")
    return (
        pd.DataFrame(
            {
                "feature": explanation.feature_names,
                "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False, kind="stable")
        .reset_index(drop=True)
    )


def save_shap_plots(
    explanation: shap.Explanation,
    features: pd.DataFrame,
    output_dir,
    *,
    max_display: int = 15,
) -> dict[str, Path]:
    """Save global bar/beeswarm and the first row's local waterfall plot."""
    if max_display < 1:
        raise ValueError("max_display must be positive")
    if explanation.values.shape != features.shape:
        raise ValueError("Explanation and features must have matching shapes")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "bar": output_dir / "shap_feature_importance.png",
        "beeswarm": output_dir / "shap_beeswarm.png",
        "waterfall": output_dir / "shap_local_waterfall.png",
    }

    for kind in ("bar", "beeswarm"):
        shap.summary_plot(
            explanation.values,
            features,
            plot_type="bar" if kind == "bar" else "dot",
            max_display=max_display,
            show=False,
        )
        plt.gcf().savefig(paths[kind], dpi=150, bbox_inches="tight")
        plt.close()

    shap.plots.waterfall(explanation[0], max_display=max_display, show=False)
    plt.gcf().savefig(paths["waterfall"], dpi=150, bbox_inches="tight")
    plt.close()
    return paths
