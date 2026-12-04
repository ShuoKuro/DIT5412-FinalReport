from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def create_class_distribution_plot(class_distribution: pd.DataFrame, path: Path) -> Path:
    scope_order = ["full_dataset_audit", "modeling_sample", "train", "test"]
    scope_labels = ["Full audit", "30k sample", "Train", "Test"]
    figure, axis = plt.subplots(figsize=(10, 4.8))
    bottom = pd.Series(0.0, index=scope_order)
    colors = {"0": "#287D8E", "1": "#C14953"}
    for label, name in (("0", "Legitimate"), ("1", "Phishing")):
        percentages = []
        for scope in scope_order:
            row = class_distribution[
                (class_distribution["scope"] == scope)
                & (class_distribution["label"].astype(str) == label)
            ].iloc[0]
            percentages.append(float(row["percentage"]))
        bars = axis.bar(
            scope_labels,
            percentages,
            bottom=[bottom[scope] for scope in scope_order],
            color=colors[label],
            label=name,
            width=0.66,
        )
        for bar, scope, percentage in zip(bars, scope_order, percentages):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bottom[scope] + percentage / 2,
                "{:.2f}%".format(percentage),
                ha="center",
                va="center",
                color="white",
                fontsize=10,
                fontweight="bold",
            )
        bottom = bottom + pd.Series(percentages, index=scope_order)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Percentage within scope")
    axis.set_title("Class proportions remain aligned after stratified sampling and splitting")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return _save(figure, path)


def create_linear_out_of_range_plot(linear: pd.DataFrame, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(9, 4.8))
    x = range(len(linear))
    width = 0.34
    below = axis.bar(
        [value - width / 2 for value in x],
        linear["below_0_percentage"],
        width,
        label="Below 0",
        color="#287D8E",
    )
    above = axis.bar(
        [value + width / 2 for value in x],
        linear["above_1_percentage"],
        width,
        label="Above 1",
        color="#C14953",
    )
    for bars in (below, above):
        for bar in bars:
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                "{:.2f}%".format(bar.get_height()),
                ha="center",
                fontsize=10,
            )
    axis.set_xticks(list(x))
    axis.set_xticklabels(linear["feature_set"])
    axis.set_ylabel("Percentage of 6,000 test predictions")
    max_percentage = max(
        linear["below_0_percentage"].max(), linear["above_1_percentage"].max()
    )
    axis.set_ylim(0, max(max_percentage + 6, 20))
    axis.set_title("Linear Regression produces unbounded scores")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return _save(figure, path)


def create_model_f1_plot(comparison: pd.DataFrame, path: Path) -> Path:
    model_order = ["linear_regression", "logistic_regression", "nonlinear_svm_rbf"]
    labels = ["Linear", "Logistic", "RBF SVM"]
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    x = range(len(model_order))
    width = 0.35
    for offset, feature_set, color in (
        (-width / 2, "full_features", "#287D8E"),
        (width / 2, "url_only_features", "#C14953"),
    ):
        values = [
            comparison[
                (comparison["model"] == model)
                & (comparison["feature_set"] == feature_set)
            ]["f1"].iloc[0]
            for model in model_order
        ]
        bars = axis.bar(
            [value + offset for value in x], values, width, label=feature_set, color=color
        )
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.00025,
                "{:.6f}".format(value),
                ha="center",
                fontsize=8,
            )
    axis.set_xticks(list(x))
    axis.set_xticklabels(labels)
    axis.set_ylim(0.988, 1.001)
    axis.set_ylabel("Test F1 (zoomed axis)")
    axis.set_title("Model comparison across feature sets")
    axis.legend(loc="lower right")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return _save(figure, path)
