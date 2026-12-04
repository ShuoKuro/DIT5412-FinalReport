from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import pandas as pd

from .config import SOURCE_ROW_ID
from .labels import coerce_binary_label, validate_target_raw_consistency

FEATURE_SET_NAMES = ("full_features", "url_only_features")


@dataclass
class SupervisedInputs:
    project_root: Path
    train: pd.DataFrame
    test: pd.DataFrame
    feature_sets: dict
    label_column: str
    feature_config: dict
    split_metadata: dict


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _validate_ids(train: pd.DataFrame, test: pd.DataFrame) -> None:
    for name, frame in (("train", train), ("test", test)):
        if frame.empty:
            raise ValueError("The {} split is empty.".format(name))
        if frame[SOURCE_ROW_ID].isna().any() or frame[SOURCE_ROW_ID].duplicated().any():
            raise ValueError("{} contains missing or duplicate source row IDs.".format(name))
    if set(train[SOURCE_ROW_ID]) & set(test[SOURCE_ROW_ID]):
        raise ValueError("Train/test source row IDs overlap; refusing to continue.")


def load_supervised_inputs(project_root: Union[str, Path] = ".") -> SupervisedInputs:
    root = Path(project_root).expanduser().resolve()
    required = [
        "processed/train.csv",
        "processed/test.csv",
        "artifacts/feature_config.json",
    ]
    missing = [relative for relative in required if not (root / relative).is_file()]
    if missing:
        raise FileNotFoundError(
            "Required step 1 outputs are missing: {}. Run run_audit.py first.".format(
                ", ".join(missing)
            )
        )

    train = pd.read_csv(root / "processed" / "train.csv")
    test = pd.read_csv(root / "processed" / "test.csv")
    feature_config = _read_json(root / "artifacts" / "feature_config.json")
    split_path = root / "processed" / "split_metadata.json"
    split_metadata = _read_json(split_path) if split_path.is_file() else {}
    config_hash = feature_config.get("dataset_sha256")
    split_hash = split_metadata.get("dataset_sha256")
    if config_hash and split_hash and config_hash != split_hash:
        raise ValueError("feature_config and split_metadata refer to different datasets.")

    label_column = feature_config["label_column"]
    feature_sets = {name: list(feature_config[name]) for name in FEATURE_SET_NAMES}
    for name, features in feature_sets.items():
        if not features or len(features) != len(set(features)):
            raise ValueError("{} must be non-empty and unique.".format(name))
    if not set(feature_sets["url_only_features"]).issubset(feature_sets["full_features"]):
        raise ValueError("url_only_features must be a subset of full_features.")

    all_features = set(feature_sets["full_features"])
    if label_column in all_features or SOURCE_ROW_ID in all_features:
        raise ValueError("The target or source row ID must not be a predictive feature.")
    required_columns = all_features | {label_column, SOURCE_ROW_ID}
    for name, frame in (("train", train), ("test", test)):
        missing_columns = sorted(required_columns - set(frame.columns))
        if missing_columns:
            raise ValueError("{} is missing columns: {}".format(name, missing_columns))
        non_numeric = [
            column
            for column in all_features
            if not pd.api.types.is_numeric_dtype(frame[column].dtype)
        ]
        if non_numeric:
            raise ValueError("Non-numeric predictive features in {}: {}".format(name, non_numeric))
        frame[label_column] = coerce_binary_label(frame[label_column])
        raw_label_column = feature_config.get("raw_label_column")
        if raw_label_column and raw_label_column in frame.columns:
            validate_target_raw_consistency(frame, raw_label_column, label_column)

    _validate_ids(train, test)
    for key, actual in (("train_rows", len(train)), ("test_rows", len(test))):
        if key in split_metadata and int(split_metadata[key]) != actual:
            raise ValueError("{} disagrees with split_metadata.json.".format(key))
    return SupervisedInputs(
        project_root=root,
        train=train,
        test=test,
        feature_sets=feature_sets,
        label_column=label_column,
        feature_config=feature_config,
        split_metadata=split_metadata,
    )
