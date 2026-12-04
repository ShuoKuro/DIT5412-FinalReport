from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .stage2_data import Stage2Inputs


@dataclass
class PreprocessingResult:
    transformer: Pipeline
    train: np.ndarray
    test: np.ndarray
    metadata: dict


@dataclass
class KMeansEvaluation:
    metrics: pd.DataFrame
    models: dict
    elbow_k: int
    silhouette_best_k: int
    recommended_k: int


def _finite_frame(frame: pd.DataFrame, features: list) -> pd.DataFrame:
    return frame[features].replace([np.inf, -np.inf], np.nan)


def fit_train_preprocessing(inputs: Stage2Inputs) -> PreprocessingResult:
    transformer = Pipeline(
        [
            ("median_imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("standard_scaler", StandardScaler()),
        ]
    )
    train_scaled = transformer.fit_transform(_finite_frame(inputs.train, inputs.features))
    test_scaled = transformer.transform(_finite_frame(inputs.test, inputs.features))
    imputer = transformer.named_steps["median_imputer"]
    scaler = transformer.named_steps["standard_scaler"]
    metadata = {
        "fit_scope": "train only",
        "test_scope": "transform only",
        "infinite_value_handling": "Replace positive/negative infinity with missing before imputation.",
        "imputation": "Train-feature medians",
        "scaling": "StandardScaler fit on imputed train features only",
        "feature_medians": dict(zip(inputs.features, imputer.statistics_.astype(float))),
        "scaler_means": dict(zip(inputs.features, scaler.mean_.astype(float))),
        "scaler_scales": dict(zip(inputs.features, scaler.scale_.astype(float))),
    }
    return PreprocessingResult(
        transformer=transformer,
        train=np.asarray(train_scaled, dtype=float),
        test=np.asarray(test_scaled, dtype=float),
        metadata=metadata,
    )


def _elbow_distances(k_values: np.ndarray, inertias: np.ndarray) -> np.ndarray:
    x = (k_values - k_values.min()) / (k_values.max() - k_values.min())
    inertia_range = inertias.max() - inertias.min()
    y = (inertias - inertias.min()) / inertia_range if inertia_range > 0 else np.zeros_like(inertias)
    start = np.array([x[0], y[0]])
    end = np.array([x[-1], y[-1]])
    line = end - start
    denominator = np.linalg.norm(line)
    if denominator == 0:
        return np.zeros_like(inertias)
    points = np.column_stack([x, y])
    return np.abs(np.cross(line, points - start)) / denominator


def _recommended_k(metrics: pd.DataFrame, elbow_k: int, tolerance: float) -> int:
    best_score = float(metrics["silhouette"].max())
    eligible = metrics[metrics["silhouette"] >= best_score - tolerance].copy()
    eligible["distance_to_elbow"] = (eligible["k"] - elbow_k).abs()
    selected = eligible.sort_values(
        ["distance_to_elbow", "k"], ascending=[True, True]
    ).iloc[0]
    return int(selected["k"])


def evaluate_k_values(
    train_scaled: np.ndarray,
    k_values,
    random_seed: int,
    n_init: int,
    silhouette_sample_size: int,
    selection_tolerance: float,
) -> KMeansEvaluation:
    k_values = sorted(set(int(k) for k in k_values))
    if len(k_values) < 2:
        raise ValueError("At least two candidate k values are required.")
    if k_values[0] < 2 or k_values[-1] >= len(train_scaled):
        raise ValueError("Every k must be at least 2 and smaller than the train row count.")
    if n_init <= 0 or silhouette_sample_size <= 0:
        raise ValueError("n_init and silhouette_sample_size must be positive.")

    models = {}
    rows = []
    sample_size = min(
        len(train_scaled), max(silhouette_sample_size, max(k_values) + 1)
    )
    previous_inertia = None
    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=random_seed,
            n_init=n_init,
            algorithm="lloyd",
        )
        labels = model.fit_predict(train_scaled)
        inertia = float(model.inertia_)
        silhouette = float(
            silhouette_score(
                train_scaled,
                labels,
                sample_size=sample_size,
                random_state=random_seed,
            )
        )
        reduction = (
            float((previous_inertia - inertia) / previous_inertia * 100)
            if previous_inertia not in (None, 0)
            else np.nan
        )
        rows.append(
            {
                "k": k,
                "inertia_sse": inertia,
                "inertia_reduction_pct": reduction,
                "silhouette": silhouette,
            }
        )
        models[k] = model
        previous_inertia = inertia

    metrics = pd.DataFrame(rows)
    metrics["elbow_distance"] = _elbow_distances(
        metrics["k"].to_numpy(dtype=float), metrics["inertia_sse"].to_numpy(dtype=float)
    )
    elbow_k = int(metrics.loc[metrics["elbow_distance"].idxmax(), "k"])
    silhouette_best_k = int(metrics.loc[metrics["silhouette"].idxmax(), "k"])
    recommended_k = _recommended_k(metrics, elbow_k, selection_tolerance)
    metrics["is_elbow"] = metrics["k"] == elbow_k
    metrics["is_silhouette_best"] = metrics["k"] == silhouette_best_k
    metrics["is_recommended"] = metrics["k"] == recommended_k
    return KMeansEvaluation(
        metrics=metrics,
        models=models,
        elbow_k=elbow_k,
        silhouette_best_k=silhouette_best_k,
        recommended_k=recommended_k,
    )
