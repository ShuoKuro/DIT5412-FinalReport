from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from .data import sha256_file
from .labels import validate_target_raw_consistency
from .reports import write_json

REFERENCE_RELATIVE = Path("artifacts") / "final_delivery" / "frozen_reference.json"


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _records(frame: pd.DataFrame, columns: list) -> list:
    return frame[columns].to_dict(orient="records")


def create_frozen_reference(project_root: Union[str, Path] = ".") -> dict:
    root = Path(project_root).resolve()
    audit = _read_json(root / "artifacts" / "audit" / "audit_summary.json")
    config = _read_json(root / "artifacts" / "feature_config.json")
    split = _read_json(root / "processed" / "split_metadata.json")
    kmeans = _read_json(root / "artifacts" / "kmeans" / "kmeans_metadata.json")
    k_metrics = pd.read_csv(root / "artifacts" / "kmeans" / "k_metrics.csv")
    risk_rates = pd.read_csv(root / "artifacts" / "kmeans" / "cluster_risk_rates.csv")
    comparison = pd.read_csv(root / "artifacts" / "evaluation" / "model_comparison.csv")
    linear = pd.read_csv(root / "artifacts" / "models" / "linear_prediction_diagnostics.csv")
    reference = {
        "dataset_sha256": audit["dataset_sha256"],
        "train_sha256": sha256_file(root / "processed" / "train.csv"),
        "test_sha256": sha256_file(root / "processed" / "test.csv"),
        "split_indices_sha256": sha256_file(root / "processed" / "split_indices.csv"),
        "audit": {
            "shape": audit["shape"],
            "total_missing_cells": audit["total_missing_cells"],
            "fully_duplicate_rows": audit["fully_duplicate_rows"],
            "label_distribution": audit["label_distribution"],
            "raw_label_distribution": audit["raw_label_distribution"],
            "label_semantics": audit["label_semantics"],
        },
        "feature_counts": {
            "full_features": len(config["full_features"]),
            "url_only_features": len(config["url_only_features"]),
        },
        "split": {
            "sample_rows": split["sample_rows"],
            "train_rows": split["train_rows"],
            "test_rows": split["test_rows"],
            "random_seed": split["random_seed"],
        },
        "kmeans": {
            "selection": kmeans["selection"],
            "metrics": _records(
                k_metrics,
                ["k", "inertia_sse", "silhouette", "elbow_distance"],
            ),
            "cluster_risk_rates": _records(
                risk_rates,
                [
                    "cluster",
                    "train_count",
                    "train_phishing_rate",
                    "test_count",
                    "test_phishing_rate",
                    "sample_count",
                    "sample_phishing_rate",
                ],
            ),
        },
        "models": {
            "comparison": _records(
                comparison,
                [
                    "feature_set",
                    "model",
                    "feature_count",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "roc_auc",
                    "tn",
                    "fp",
                    "fn",
                    "tp",
                ],
            ),
            "linear_diagnostics": _records(
                linear,
                [
                    "feature_set",
                    "test_rows",
                    "below_0_count",
                    "below_0_percentage",
                    "above_1_count",
                    "above_1_percentage",
                    "outside_0_1_count",
                    "outside_0_1_percentage",
                    "prediction_min",
                    "prediction_max",
                ],
            ),
        },
    }
    write_json(root / REFERENCE_RELATIVE, reference)
    return reference


def load_frozen_reference(project_root: Union[str, Path] = ".") -> dict:
    return _read_json(Path(project_root).resolve() / REFERENCE_RELATIVE)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("Frozen-reference validation failed: " + message)


def _compare_records(actual: pd.DataFrame, expected_records: list, keys: list, values: list) -> None:
    expected = pd.DataFrame(expected_records)
    actual_sorted = actual.sort_values(keys).reset_index(drop=True)
    expected_sorted = expected.sort_values(keys).reset_index(drop=True)
    _require(len(actual_sorted) == len(expected_sorted), "row-count mismatch")
    for key in keys:
        _require(actual_sorted[key].tolist() == expected_sorted[key].tolist(), "key mismatch: " + key)
    for value in values:
        np.testing.assert_allclose(
            actual_sorted[value].to_numpy(dtype=float),
            expected_sorted[value].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-12,
            err_msg="Frozen-reference mismatch in " + value,
        )


def validate_stage1(result, reference: dict) -> None:
    _require(result.audit.summary["dataset_sha256"] == reference["dataset_sha256"], "dataset hash")
    _require(result.audit.summary["label_column"] == "is_phishing", "modeling target name")
    _require(
        result.audit.summary["label_semantics"] == reference["audit"]["label_semantics"],
        "label semantics",
    )
    _require(
        result.audit.summary["label_distribution"] == reference["audit"]["label_distribution"],
        "modeling target distribution",
    )
    _require(
        result.audit.summary["raw_label_distribution"]
        == reference["audit"]["raw_label_distribution"],
        "raw label distribution",
    )
    _require(result.audit.summary["shape"] == reference["audit"]["shape"], "audit shape")
    _require(
        result.audit.summary["total_missing_cells"] == reference["audit"]["total_missing_cells"],
        "missing-cell count",
    )
    _require(
        result.audit.summary["fully_duplicate_rows"] == reference["audit"]["fully_duplicate_rows"],
        "duplicate-row count",
    )
    _require(len(result.features.full_features) == reference["feature_counts"]["full_features"], "full feature count")
    _require(len(result.features.url_only_features) == reference["feature_counts"]["url_only_features"], "URL feature count")
    root = result.project_root
    validate_target_raw_consistency(result.split.train, "label", "is_phishing")
    validate_target_raw_consistency(result.split.test, "label", "is_phishing")
    _require(sha256_file(root / "processed" / "train.csv") == reference["train_sha256"], "train.csv hash")
    _require(sha256_file(root / "processed" / "test.csv") == reference["test_sha256"], "test.csv hash")
    _require(
        sha256_file(root / "processed" / "split_indices.csv") == reference["split_indices_sha256"],
        "split index hash",
    )


def validate_stage2(result, reference: dict) -> None:
    expected = reference["kmeans"]
    _require(result.selected_k == expected["selection"]["selected_k"], "selected k")
    _require(
        result.evaluation.elbow_k == expected["selection"]["elbow_k"],
        "Elbow k",
    )
    _compare_records(
        result.evaluation.metrics,
        expected["metrics"],
        ["k"],
        ["inertia_sse", "silhouette", "elbow_distance"],
    )
    _compare_records(
        result.profiles.risk_rates,
        expected["cluster_risk_rates"],
        ["cluster"],
        [
            "train_count",
            "train_phishing_rate",
            "test_count",
            "test_phishing_rate",
            "sample_count",
            "sample_phishing_rate",
        ],
    )


def validate_stage3(result, reference: dict) -> None:
    _compare_records(
        result.comparison,
        reference["models"]["comparison"],
        ["feature_set", "model"],
        [
            "feature_count",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "tn",
            "fp",
            "fn",
            "tp",
        ],
    )
    _compare_records(
        result.linear_diagnostics,
        reference["models"]["linear_diagnostics"],
        ["feature_set"],
        [
            "test_rows",
            "below_0_count",
            "below_0_percentage",
            "above_1_count",
            "above_1_percentage",
            "outside_0_1_count",
            "outside_0_1_percentage",
            "prediction_min",
            "prediction_max",
        ],
    )
