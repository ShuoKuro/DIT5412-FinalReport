from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from .supervised_data import FEATURE_SET_NAMES
from .supervised_models import MODEL_DISPLAY_NAMES, MODEL_NAMES

MODEL_COLORS = {
    "linear_regression": "#6B7280",
    "logistic_regression": "#287D8E",
    "nonlinear_svm_rbf": "#C14953",
}


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)
    return path


def plot_confusion_matrices(comparison: pd.DataFrame, path: Path) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row_index, feature_set in enumerate(FEATURE_SET_NAMES):
        for column_index, model_name in enumerate(MODEL_NAMES):
            axis = axes[row_index, column_index]
            row = comparison[
                (comparison["feature_set"] == feature_set)
                & (comparison["model"] == model_name)
            ].iloc[0]
            matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
            image = axis.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    axis.text(
                        j,
                        i,
                        "{:,}".format(matrix[i, j]),
                        ha="center",
                        va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                        fontsize=12,
                    )
            axis.set_xticks([0, 1])
            axis.set_xticklabels(["Legitimate (0)", "Phishing (1)"])
            axis.set_yticks([0, 1])
            axis.set_yticklabels(["Legitimate (0)", "Phishing (1)"])
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Actual")
            axis.set_title("{}\n{}".format(MODEL_DISPLAY_NAMES[model_name], feature_set))
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("Test confusion matrices: [[TN, FP], [FN, TP]]", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(figure, path)


def plot_roc_curves(
    predictions: dict,
    comparison: pd.DataFrame,
    path: Path,
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    for axis, feature_set in zip(axes, FEATURE_SET_NAMES):
        for model_name in MODEL_NAMES:
            frame = predictions[(feature_set, model_name)]
            fpr, tpr, _ = roc_curve(frame["y_true"], frame["score"])
            roc_auc = comparison[
                (comparison["feature_set"] == feature_set)
                & (comparison["model"] == model_name)
            ]["roc_auc"].iloc[0]
            axis.plot(
                fpr,
                tpr,
                linewidth=2,
                color=MODEL_COLORS[model_name],
                label="{} (AUC={:.4f})".format(MODEL_DISPLAY_NAMES[model_name], roc_auc),
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="#9CA3AF", label="Chance")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.set_title("ROC: {}".format(feature_set))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, loc="lower right")
    figure.tight_layout()
    return _save(figure, path)


def plot_logistic_coefficients(coefficients: pd.DataFrame, top_n: int, path: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(17.5, 8.2))
    for axis, feature_set in zip(axes, FEATURE_SET_NAMES):
        selected = coefficients[coefficients["feature_set"] == feature_set].head(top_n)
        selected = selected.sort_values("coefficient", ascending=True)
        colors = ["#C14953" if value > 0 else "#287D8E" for value in selected["coefficient"]]
        axis.barh(selected["feature"], selected["coefficient"], color=colors, alpha=0.8)
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title("{}\nTop {} by absolute coefficient".format(feature_set, top_n))
        axis.set_xlabel("Coefficient on train-standardized feature")
        axis.grid(axis="x", alpha=0.25)
        axis.tick_params(axis="y", labelsize=8)
    figure.suptitle("Logistic Regression coefficients: red increases phishing log-odds", fontsize=14)
    figure.tight_layout(rect=(0.02, 0.01, 0.99, 0.94), w_pad=3.0)
    return _save(figure, path)
