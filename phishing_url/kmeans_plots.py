from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_elbow(metrics: pd.DataFrame, elbow_k: int, selected_k: int, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(metrics["k"], metrics["inertia_sse"], marker="o", color="#287D8E")
    axis.axvline(elbow_k, linestyle="--", color="#6B7280", label="Elbow k={}".format(elbow_k))
    axis.axvline(selected_k, linestyle=":", color="#C14953", label="Selected k={}".format(selected_k))
    axis.set_xticks(metrics["k"])
    axis.set_xlabel("Number of clusters (k)")
    axis.set_ylabel("Inertia / SSE")
    axis.set_title("K-means Elbow evaluation (train only)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    return _save(figure, path)


def plot_silhouette(metrics: pd.DataFrame, best_k: int, selected_k: int, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(metrics["k"], metrics["silhouette"], marker="o", color="#287D8E")
    axis.axvline(best_k, linestyle="--", color="#6B7280", label="Best silhouette k={}".format(best_k))
    axis.axvline(selected_k, linestyle=":", color="#C14953", label="Selected k={}".format(selected_k))
    axis.set_xticks(metrics["k"])
    axis.set_xlabel("Number of clusters (k)")
    axis.set_ylabel("Silhouette score")
    axis.set_title("K-means Silhouette evaluation (train only)")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    return _save(figure, path)
