from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import pandas as pd

from .config import SOURCE_ROW_ID
from .labels import coerce_binary_label, validate_target_raw_consistency


@dataclass
class Stage2Inputs:
    project_root: Path
    train: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame
    features: list
    label_column: str
    feature_config: dict
    audit_summary: dict
    audit_columns: pd.DataFrame
    audit_numeric: pd.DataFrame
    split_metadata: dict


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _require_stage1_files(root: Path) -> None:
    required = [
        "processed/train.csv",
        "processed/test.csv",
        "artifacts/feature_config.json",
        "artifacts/audit/audit_summary.json",
        "artifacts/audit/column_audit.csv",
        "artifacts/audit/numeric_anomalies.csv",
    ]
    missing = [relative for relative in required if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(
            "Step 1 outputs are missing: {}. Run run_audit.py on the fixed local "
            "dataset before stage 2.".format(", ".join(missing))
        )


def _validate_split_ids(train: pd.DataFrame, test: pd.DataFrame) -> None:
    for name, frame in (("train", train), ("test", test)):
        if frame.empty:
            raise ValueError("The {} split is empty.".format(name))
        if frame[SOURCE_ROW_ID].isna().any() or frame[SOURCE_ROW_ID].duplicated().any():
            raise ValueError("{} contains missing or duplicate source row IDs.".format(name))
    overlap = set(train[SOURCE_ROW_ID]) & set(test[SOURCE_ROW_ID])
    if overlap:
        raise ValueError("Train/test source row IDs overlap; refusing to continue.")


def _validate_dataset_hashes(feature_config: dict, audit_summary: dict, split: dict) -> None:
    hashes = {
        "feature_config": feature_config.get("dataset_sha256"),
        "audit_summary": audit_summary.get("dataset_sha256"),
        "split_metadata": split.get("dataset_sha256"),
    }
    present = {name: value for name, value in hashes.items() if value}
    if len(set(present.values())) > 1:
        raise ValueError("Step 1 artifacts refer to different dataset hashes: {}".format(present))


def load_stage2_inputs(project_root: Union[str, Path] = ".") -> Stage2Inputs:
    root = Path(project_root).expanduser().resolve()
    _require_stage1_files(root)
    train = pd.read_csv(root / "processed" / "train.csv")
    test = pd.read_csv(root / "processed" / "test.csv")
    feature_config = _read_json(root / "artifacts" / "feature_config.json")
    audit_summary = _read_json(root / "artifacts" / "audit" / "audit_summary.json")
    audit_columns = pd.read_csv(root / "artifacts" / "audit" / "column_audit.csv")
    audit_numeric = pd.read_csv(root / "artifacts" / "audit" / "numeric_anomalies.csv")
    split_path = root / "processed" / "split_metadata.json"
    split_metadata = _read_json(split_path) if split_path.is_file() else {}
    _validate_dataset_hashes(feature_config, audit_summary, split_metadata)

    label_column = feature_config["label_column"]
    features = list(feature_config["full_features"])
    if not features or len(features) != len(set(features)):
        raise ValueError("feature_config.full_features must be non-empty and unique.")
    if label_column in features or SOURCE_ROW_ID in features:
        raise ValueError("The target or source row ID must not be a predictive feature.")
    required = set(features + [label_column, SOURCE_ROW_ID])
    for name, frame in (("train", train), ("test", test)):
        missing_columns = sorted(required - set(frame.columns))
        if missing_columns:
            raise ValueError("{} is missing columns: {}".format(name, missing_columns))
        non_numeric = [
            column
            for column in features
            if not pd.api.types.is_numeric_dtype(frame[column].dtype)
        ]
        if non_numeric:
            raise ValueError("Non-numeric predictive features in {}: {}".format(name, non_numeric))
        frame[label_column] = coerce_binary_label(frame[label_column])
        raw_label_column = feature_config.get("raw_label_column")
        if raw_label_column and raw_label_column in frame.columns:
            validate_target_raw_consistency(frame, raw_label_column, label_column)

    _validate_split_ids(train, test)
    if split_metadata:
        expected_rows = {
            "train_rows": len(train),
            "test_rows": len(test),
        }
        for key, actual in expected_rows.items():
            if key in split_metadata and int(split_metadata[key]) != actual:
                raise ValueError("{} disagrees with split_metadata.json.".format(key))

    sample = pd.concat([train, test], ignore_index=True)
    return Stage2Inputs(
        project_root=root,
        train=train,
        test=test,
        sample=sample,
        features=features,
        label_column=label_column,
        feature_config=feature_config,
        audit_summary=audit_summary,
        audit_columns=audit_columns,
        audit_numeric=audit_numeric,
        split_metadata=split_metadata,
    )
