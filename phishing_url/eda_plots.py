from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stage2_data import Stage2Inputs

CLASS_COLORS = {0: "#287D8E", 1: "#C14953"}
CLASS_NAMES = {0: "Legitimate (0)", 1: "Phishing (1)"}


def _save_figure(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(figure)
    return path


def _finite_by_class(train: pd.DataFrame, feature: str, label_column: str) -> dict:
    result = {}
    for label in (0, 1):
        values = train.loc[train[label_column] == label, feature].to_numpy(
            dtype=float, na_value=np.nan
        )
        result[label] = values[np.isfinite(values)]
    return result


def plot_key_distributions(inputs: Stage2Inputs, key_features: list, path: Path) -> Path:
    columns = min(3, len(key_features))
    rows = math.ceil(len(key_features) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, feature in zip(axes, key_features):
        values = _finite_by_class(inputs.train, feature, inputs.label_column)
        combined = np.concatenate([values[0], values[1]])
        bins = np.histogram_bin_edges(combined, bins=30)
        for label in (0, 1):
            axis.hist(
                values[label],
                bins=bins,
                density=True,
                alpha=0.55,
                color=CLASS_COLORS[label],
                label=CLASS_NAMES[label],
            )
        axis.set_title(feature)
        axis.set_ylabel("Density")
        axis.grid(alpha=0.2)
    for axis in axes[len(key_features) :]:
        axis.set_visible(False)
    axes[0].legend(fontsize=8)
    figure.suptitle("Key feature distributions (train only, unscaled)", fontsize=14, y=0.985)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(figure, path)


def plot_class_boxplots(inputs: Stage2Inputs, key_features: list, path: Path) -> Path:
    columns = min(3, len(key_features))
    rows = math.ceil(len(key_features) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for axis, feature in zip(axes, key_features):
        values = _finite_by_class(inputs.train, feature, inputs.label_column)
        boxes = axis.boxplot(
            [values[0], values[1]],
            patch_artist=True,
            showfliers=False,
        )
        axis.set_xticks([1, 2])
        axis.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
        for box, label in zip(boxes["boxes"], (0, 1)):
            box.set_facecolor(CLASS_COLORS[label])
            box.set_alpha(0.65)
        axis.set_title(feature)
        axis.tick_params(axis="x", labelsize=8)
        axis.grid(axis="y", alpha=0.2)
    for axis in axes[len(key_features) :]:
        axis.set_visible(False)
    figure.suptitle("Class-grouped boxplots (train only; outliers hidden)", fontsize=14, y=0.985)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_figure(figure, path)


def plot_correlation_heatmap(matrix: pd.DataFrame, path: Path) -> Path:
    size = max(10, min(22, len(matrix.columns) * 0.36 + 4))
    figure, axis = plt.subplots(figsize=(size, size * 0.88))
    color_map = plt.get_cmap("coolwarm").copy()
    color_map.set_bad("#E5E7EB")
    image = axis.imshow(
        np.ma.masked_invalid(matrix.to_numpy(dtype=float)),
        cmap=color_map,
        vmin=-1,
        vmax=1,
        aspect="auto",
    )
    font_size = max(4, 9 - len(matrix.columns) * 0.09)
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_xticklabels(matrix.columns, rotation=90, fontsize=font_size)
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_yticklabels(matrix.index, fontsize=font_size)
    axis.set_title("Pearson correlation heatmap (train only)")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Correlation")
    figure.tight_layout()
    return _save_figure(figure, path)
