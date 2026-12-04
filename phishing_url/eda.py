from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .labels import TARGET_LABEL_MEANINGS
from .stage2_data import Stage2Inputs


@dataclass
class EdaResult:
    class_distribution: pd.DataFrame
    numeric_summary: pd.DataFrame
    feature_effects: pd.DataFrame
    correlation_matrix: pd.DataFrame
    high_correlation_pairs: pd.DataFrame
    key_features: list
    summary: dict


def _distribution_rows(scope: str, labels: pd.Series) -> list:
    counts = labels.value_counts().sort_index()
    return [
        {
            "scope": scope,
            "label": str(label),
            "class_name": TARGET_LABEL_MEANINGS[int(label)],
            "count": int(count),
            "percentage": float(count / len(labels) * 100),
        }
        for label, count in counts.items()
    ]


def build_class_distribution(inputs: Stage2Inputs) -> pd.DataFrame:
    rows = []
    for record in inputs.audit_summary.get("label_distribution", []):
        rows.append(
            {
                "scope": "full_dataset_audit",
                "label": str(record["label"]),
                "class_name": record.get(
                    "class_name", TARGET_LABEL_MEANINGS[int(record["label"])]
                ),
                "count": int(record["count"]),
                "percentage": float(record["percentage"]),
            }
        )
    for scope, frame in (
        ("modeling_sample", inputs.sample),
        ("train", inputs.train),
        ("test", inputs.test),
    ):
        rows.extend(_distribution_rows(scope, frame[inputs.label_column]))
    return pd.DataFrame(rows)


def _finite_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(values[np.isfinite(values)], dtype=float)


def _summary_statistics(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    finite = pd.Series(values[np.isfinite(values)], dtype=float)
    result = {
        "sample_count": int(len(values)),
        "sample_missing_count": int(np.isnan(values).sum()),
        "sample_infinite_count": int(np.isinf(values).sum()),
        "sample_finite_count": int(len(finite)),
    }
    if finite.empty:
        result.update(
            {
                key: np.nan
                for key in (
                    "sample_mean",
                    "sample_std",
                    "sample_min",
                    "sample_p01",
                    "sample_q1",
                    "sample_median",
                    "sample_q3",
                    "sample_p99",
                    "sample_max",
                )
            }
        )
    else:
        result.update(
            {
                "sample_mean": float(finite.mean()),
                "sample_std": float(finite.std()),
                "sample_min": float(finite.min()),
                "sample_p01": float(finite.quantile(0.01)),
                "sample_q1": float(finite.quantile(0.25)),
                "sample_median": float(finite.median()),
                "sample_q3": float(finite.quantile(0.75)),
                "sample_p99": float(finite.quantile(0.99)),
                "sample_max": float(finite.max()),
            }
        )
    return result


def build_numeric_summary(inputs: Stage2Inputs) -> pd.DataFrame:
    audit_lookup = inputs.audit_numeric.set_index("column")
    rows = []
    for feature in inputs.features:
        row = {"feature": feature, **_summary_statistics(inputs.sample[feature])}
        train_values = pd.to_numeric(inputs.train[feature], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        train_finite = pd.Series(train_values[np.isfinite(train_values)], dtype=float)
        row["train_count"] = int(len(train_values))
        row["train_finite_count"] = int(len(train_finite))
        for key, value in (
            ("train_mean", train_finite.mean()),
            ("train_std", train_finite.std()),
            ("train_min", train_finite.min()),
            ("train_q1", train_finite.quantile(0.25)),
            ("train_median", train_finite.median()),
            ("train_q3", train_finite.quantile(0.75)),
            ("train_max", train_finite.max()),
        ):
            row[key] = float(value) if pd.notna(value) else np.nan
        test_mean = _finite_values(inputs.test[feature]).mean()
        row["test_mean"] = float(test_mean) if pd.notna(test_mean) else np.nan
        if feature in audit_lookup.index:
            audit_row = audit_lookup.loc[feature]
            for source, target in (
                ("mean", "full_audit_mean"),
                ("std", "full_audit_std"),
                ("min", "full_audit_min"),
                ("max", "full_audit_max"),
                ("iqr_extreme_count", "full_audit_iqr_extreme_count"),
            ):
                row[target] = audit_row.get(source, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_feature_effects(inputs: Stage2Inputs) -> pd.DataFrame:
    rows = []
    for feature in inputs.features:
        legitimate = _finite_values(
            inputs.train.loc[inputs.train[inputs.label_column] == 0, feature]
        )
        phishing = _finite_values(
            inputs.train.loc[inputs.train[inputs.label_column] == 1, feature]
        )
        legitimate_variance = float(legitimate.var()) if len(legitimate) > 1 else np.nan
        phishing_variance = float(phishing.var()) if len(phishing) > 1 else np.nan
        pooled_std = np.sqrt((legitimate_variance + phishing_variance) / 2)
        mean_difference = float(phishing.mean() - legitimate.mean())
        cohens_d = (
            mean_difference / pooled_std
            if np.isfinite(pooled_std) and pooled_std > 0
            else np.nan
        )
        rows.append(
            {
                "feature": feature,
                "legitimate_count": int(len(legitimate)),
                "phishing_count": int(len(phishing)),
                "legitimate_mean": float(legitimate.mean()),
                "phishing_mean": float(phishing.mean()),
                "legitimate_median": float(legitimate.median()),
                "phishing_median": float(phishing.median()),
                "mean_difference_phishing_minus_legitimate": mean_difference,
                "cohens_d": float(cohens_d),
                "abs_cohens_d": abs(float(cohens_d)),
                "risk_direction": (
                    "higher_in_phishing"
                    if mean_difference > 0
                    else "lower_in_phishing"
                    if mean_difference < 0
                    else "no_mean_difference"
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["abs_cohens_d", "feature"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def compute_correlations(
    train: pd.DataFrame, features: list, threshold: float
) -> tuple:
    if not 0 < threshold <= 1:
        raise ValueError("Correlation threshold must be in (0, 1].")
    numeric = train[features].replace([np.inf, -np.inf], np.nan)
    matrix = numeric.corr(method="pearson")
    rows = []
    for first, second in combinations(features, 2):
        correlation = matrix.loc[first, second]
        if pd.notna(correlation) and abs(correlation) >= threshold:
            rows.append(
                {
                    "feature_1": first,
                    "feature_2": second,
                    "pearson_correlation": float(correlation),
                    "abs_correlation": abs(float(correlation)),
                }
            )
    pairs = pd.DataFrame(
        rows,
        columns=["feature_1", "feature_2", "pearson_correlation", "abs_correlation"],
    )
    if not pairs.empty:
        pairs = pairs.sort_values(
            ["abs_correlation", "feature_1", "feature_2"],
            ascending=[False, True, True],
        ).reset_index(drop=True)
    return matrix, pairs


def select_key_features(effects: pd.DataFrame, features: list, top_n: int) -> list:
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    selected = effects.dropna(subset=["abs_cohens_d"])["feature"].head(top_n).tolist()
    for feature in features:
        if len(selected) >= top_n:
            break
        if feature not in selected:
            selected.append(feature)
    return selected


def analyze_eda(
    inputs: Stage2Inputs, top_n: int, correlation_threshold: float
) -> EdaResult:
    class_distribution = build_class_distribution(inputs)
    numeric_summary = build_numeric_summary(inputs)
    effects = compute_feature_effects(inputs)
    correlation_matrix, high_pairs = compute_correlations(
        inputs.train, inputs.features, correlation_threshold
    )
    key_features = select_key_features(effects, inputs.features, top_n)
    summary = {
        "full_dataset_audit": {
            key: inputs.audit_summary.get(key)
            for key in (
                "dataset_sha256",
                "shape",
                "total_missing_cells",
                "rows_with_missing",
                "fully_duplicate_rows",
            )
        },
        "modeling_sample_rows": int(len(inputs.sample)),
        "train_rows": int(len(inputs.train)),
        "test_rows": int(len(inputs.test)),
        "feature_count": len(inputs.features),
        "key_features": key_features,
        "feature_ranking_scope": "train only",
        "plot_scope": "train only",
        "plot_notes": (
            "Histograms use finite, unscaled values. Boxplots hide outliers for "
            "readability; the numeric tables retain all extreme-value diagnostics."
        ),
        "correlation_method": "Pearson on train, pairwise complete finite values",
        "high_correlation_threshold": correlation_threshold,
        "high_correlation_pair_count": int(len(high_pairs)),
        "top_train_class_effects": effects.head(10).to_dict(orient="records"),
        "top_high_correlation_pairs": high_pairs.head(20).to_dict(orient="records"),
    }
    return EdaResult(
        class_distribution=class_distribution,
        numeric_summary=numeric_summary,
        feature_effects=effects,
        correlation_matrix=correlation_matrix,
        high_correlation_pairs=high_pairs,
        key_features=key_features,
        summary=summary,
    )
