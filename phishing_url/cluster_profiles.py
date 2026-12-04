from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import MIN_CLUSTER_PROFILING_FRACTION, SOURCE_ROW_ID
from .stage2_data import Stage2Inputs


@dataclass
class ClusterProfiles:
    assignments: pd.DataFrame
    sizes: pd.DataFrame
    raw_means: pd.DataFrame
    standardized_means: pd.DataFrame
    risk_rates: pd.DataFrame
    key_features: pd.DataFrame
    risk_summary: dict


def _assignments(inputs: Stage2Inputs, train_clusters: np.ndarray, test_clusters: np.ndarray) -> pd.DataFrame:
    frames = []
    for split, frame, clusters in (
        ("train", inputs.train, train_clusters),
        ("test", inputs.test, test_clusters),
    ):
        frames.append(
            pd.DataFrame(
                {
                    SOURCE_ROW_ID: frame[SOURCE_ROW_ID].to_numpy(),
                    "split": split,
                    "cluster": np.asarray(clusters, dtype=int),
                    inputs.label_column: frame[inputs.label_column].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).sort_values(
        [SOURCE_ROW_ID, "split"], ignore_index=True
    )


def _cluster_sizes(assignments: pd.DataFrame, clusters: range) -> pd.DataFrame:
    rows = []
    for scope, frame in (
        ("train", assignments[assignments["split"] == "train"]),
        ("test", assignments[assignments["split"] == "test"]),
        ("modeling_sample", assignments),
    ):
        counts = frame["cluster"].value_counts()
        for cluster in clusters:
            count = int(counts.get(cluster, 0))
            rows.append(
                {
                    "cluster": cluster,
                    "scope": scope,
                    "count": count,
                    "percentage": float(count / len(frame) * 100),
                }
            )
    return pd.DataFrame(rows)


def _risk_rates(assignments: pd.DataFrame, label_column: str, clusters: range) -> pd.DataFrame:
    rows = []
    for cluster in clusters:
        row = {"cluster": cluster}
        for scope, mask in (
            ("train", assignments["split"] == "train"),
            ("test", assignments["split"] == "test"),
            ("sample", np.ones(len(assignments), dtype=bool)),
        ):
            scoped = assignments[mask]
            selected = scoped[scoped["cluster"] == cluster]
            row[scope + "_count"] = int(len(selected))
            row[scope + "_phishing_rate"] = float(selected[label_column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _key_feature_rows(
    cluster: int,
    risk_group: str,
    phishing_rate: float,
    standardized_means: pd.DataFrame,
    raw_means: pd.DataFrame,
    overall_standardized: pd.Series,
    overall_raw: pd.Series,
    top_n: int,
) -> list:
    deviations = standardized_means.loc[cluster] - overall_standardized
    directions = {
        "higher_than_train_average": deviations.sort_values(ascending=False).head(top_n),
        "lower_than_train_average": deviations.sort_values(ascending=True).head(top_n),
    }
    rows = []
    for direction, features in directions.items():
        for feature, deviation in features.items():
            rows.append(
                {
                    "risk_group": risk_group,
                    "cluster": cluster,
                    "train_phishing_rate": phishing_rate,
                    "direction": direction,
                    "feature": feature,
                    "standardized_cluster_mean": float(standardized_means.loc[cluster, feature]),
                    "standardized_train_mean": float(overall_standardized[feature]),
                    "standardized_deviation": float(deviation),
                    "raw_cluster_mean": float(raw_means.loc[cluster, feature]),
                    "raw_train_mean": float(overall_raw[feature]),
                }
            )
    return rows


def profile_clusters(
    inputs: Stage2Inputs,
    train_scaled: np.ndarray,
    train_clusters: np.ndarray,
    test_clusters: np.ndarray,
    n_clusters: int,
    top_n: int = 5,
) -> ClusterProfiles:
    assignments = _assignments(inputs, train_clusters, test_clusters)
    clusters = range(n_clusters)
    sizes = _cluster_sizes(assignments, clusters)
    risk_rates = _risk_rates(assignments, inputs.label_column, clusters)

    raw_train = inputs.train[inputs.features].replace([np.inf, -np.inf], np.nan)
    raw_means = raw_train.assign(cluster=train_clusters).groupby("cluster").mean()
    raw_means = raw_means.reindex(clusters)[inputs.features]
    standardized_means = (
        pd.DataFrame(train_scaled, columns=inputs.features)
        .assign(cluster=train_clusters)
        .groupby("cluster")
        .mean()
        .reindex(clusters)[inputs.features]
    )
    overall_raw = raw_train.mean()
    overall_standardized = pd.Series(
        train_scaled.mean(axis=0), index=inputs.features, dtype=float
    )

    minimum_support = max(
        30, int(np.ceil(len(inputs.train) * MIN_CLUSTER_PROFILING_FRACTION))
    )
    eligible = risk_rates[risk_rates["train_count"] >= minimum_support]
    if eligible.empty:
        raise ValueError("No cluster has enough support for broad risk profiling.")
    high_row = eligible.sort_values(
        ["train_phishing_rate", "train_count", "cluster"],
        ascending=[False, False, True],
    ).iloc[0]
    low_row = eligible.sort_values(
        ["train_phishing_rate", "train_count", "cluster"],
        ascending=[True, False, True],
    ).iloc[0]
    micro_clusters = risk_rates[risk_rates["train_count"] < minimum_support]
    key_rows = []
    risk_summary = {
        "label_usage": "Post-hoc is_phishing rates only; labels were not used in K-means fitting.",
        "positive_class": "is_phishing = 1 (raw label = 0)",
        "minimum_train_support": minimum_support,
        "selection_basis": (
            "Highest/lowest post-hoc train phishing rate among clusters meeting "
            "the minimum support; micro-clusters are reported separately."
        ),
        "micro_clusters": [
            {
                **record,
                "interpretation": (
                    "Insufficient support for a stable high- or low-risk label; "
                    "treat as an anomaly-review queue."
                ),
            }
            for record in micro_clusters.to_dict(orient="records")
        ],
    }
    for risk_group, row in (("high_risk", high_row), ("low_risk", low_row)):
        cluster = int(row["cluster"])
        rows = _key_feature_rows(
            cluster=cluster,
            risk_group=risk_group,
            phishing_rate=float(row["train_phishing_rate"]),
            standardized_means=standardized_means,
            raw_means=raw_means,
            overall_standardized=overall_standardized,
            overall_raw=overall_raw,
            top_n=top_n,
        )
        key_rows.extend(rows)
        risk_summary[risk_group + "_cluster"] = {
            "cluster": cluster,
            "train_count": int(row["train_count"]),
            "test_count": int(row["test_count"]),
            "train_phishing_rate": float(row["train_phishing_rate"]),
            "test_phishing_rate": float(row["test_phishing_rate"]),
            "sample_phishing_rate": float(row["sample_phishing_rate"]),
            "higher_than_train_average": [
                record
                for record in rows
                if record["direction"] == "higher_than_train_average"
            ],
            "lower_than_train_average": [
                record
                for record in rows
                if record["direction"] == "lower_than_train_average"
            ],
        }

    return ClusterProfiles(
        assignments=assignments,
        sizes=sizes,
        raw_means=raw_means,
        standardized_means=standardized_means,
        risk_rates=risk_rates,
        key_features=pd.DataFrame(key_rows),
        risk_summary=risk_summary,
    )
