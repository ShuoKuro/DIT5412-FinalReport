from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class FeaturePreprocessing:
    transformer: Pipeline
    train: np.ndarray
    test: np.ndarray
    metadata: dict


def fit_feature_preprocessing(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list,
    feature_set_name: str,
) -> FeaturePreprocessing:
    train_numeric = train[features].replace([np.inf, -np.inf], np.nan)
    test_numeric = test[features].replace([np.inf, -np.inf], np.nan)
    transformer = Pipeline(
        [
            ("median_imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("standard_scaler", StandardScaler()),
        ]
    )
    train_scaled = transformer.fit_transform(train_numeric)
    test_scaled = transformer.transform(test_numeric)
    imputer = transformer.named_steps["median_imputer"]
    scaler = transformer.named_steps["standard_scaler"]
    metadata = {
        "feature_set": feature_set_name,
        "feature_count": len(features),
        "features": features,
        "fit_scope": "train only",
        "test_scope": "transform only",
        "infinite_value_handling": "Replace infinity with missing, then use train medians.",
        "feature_medians": dict(zip(features, imputer.statistics_.astype(float))),
        "scaler_means": dict(zip(features, scaler.mean_.astype(float))),
        "scaler_scales": dict(zip(features, scaler.scale_.astype(float))),
    }
    return FeaturePreprocessing(
        transformer=transformer,
        train=np.asarray(train_scaled, dtype=float),
        test=np.asarray(test_scaled, dtype=float),
        metadata=metadata,
    )
