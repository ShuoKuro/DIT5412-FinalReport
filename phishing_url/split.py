from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SOURCE_ROW_ID
from .labels import RAW_LABEL_MEANINGS, TARGET_LABEL_MEANINGS, validate_target_raw_consistency


@dataclass
class SplitResult:
    train: pd.DataFrame
    test: pd.DataFrame
    indices: pd.DataFrame
    metadata: dict


def _distribution(series: pd.Series) -> Dict[str, dict]:
    counts = series.value_counts().sort_index()
    return {
        str(label): {
            "count": int(count),
            "percentage": float(count / len(series) * 100),
        }
        for label, count in counts.items()
    }


def deduplicate_with_source_ids(frame: pd.DataFrame) -> pd.DataFrame:
    if SOURCE_ROW_ID in frame.columns:
        raise ValueError("Input dataset uses reserved column {!r}.".format(SOURCE_ROW_ID))
    deduplicated = frame.drop_duplicates(keep="first").copy()
    deduplicated.insert(0, SOURCE_ROW_ID, deduplicated.index.to_numpy())
    return deduplicated.reset_index(drop=True)


def stratified_sample(
    frame: pd.DataFrame,
    label_column: str,
    sample_size: int,
    random_seed: int,
) -> pd.DataFrame:
    if sample_size <= 0:
        raise ValueError("sample_size must be positive.")
    if sample_size > len(frame):
        raise ValueError(
            "Cannot sample {:,} rows from {:,} deduplicated rows.".format(
                sample_size, len(frame)
            )
        )
    if sample_size == len(frame):
        return frame.copy()

    positions = np.arange(len(frame))
    sample_positions, _ = train_test_split(
        positions,
        train_size=sample_size,
        random_state=random_seed,
        shuffle=True,
        stratify=frame[label_column],
    )
    return frame.iloc[np.sort(sample_positions)].copy().reset_index(drop=True)


def split_sample(
    sample: pd.DataFrame,
    label_column: str,
    full_features: List[str],
    test_size: float,
    random_seed: int,
    raw_label_column: str = None,
) -> SplitResult:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    positions = np.arange(len(sample))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=test_size,
        random_state=random_seed,
        shuffle=True,
        stratify=sample[raw_label_column] if raw_label_column is not None else sample[label_column],
    )
    train_positions = np.sort(train_positions)
    test_positions = np.sort(test_positions)
    if raw_label_column is not None:
        validate_target_raw_consistency(sample, raw_label_column, label_column)
    provenance_columns = [raw_label_column] if raw_label_column is not None else []
    model_columns = [SOURCE_ROW_ID] + full_features + provenance_columns + [label_column]

    train = sample.iloc[train_positions][model_columns].copy().reset_index(drop=True)
    test = sample.iloc[test_positions][model_columns].copy().reset_index(drop=True)
    split_names = np.empty(len(sample), dtype=object)
    split_names[train_positions] = "train"
    split_names[test_positions] = "test"
    indices = pd.DataFrame(
        {
            SOURCE_ROW_ID: sample[SOURCE_ROW_ID].to_numpy(),
            "split": split_names,
        }
    ).sort_values(SOURCE_ROW_ID, ignore_index=True)

    _validate_splits(sample, train, test, indices)
    metadata = {
        "random_seed": random_seed,
        "sampling_method": "stratified_train_test_split",
        "sample_rows": int(len(sample)),
        "test_fraction": float(test_size),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "stratified": True,
        "stratification_column": raw_label_column or label_column,
        "label_column": label_column,
        "raw_label_column": raw_label_column,
        "positive_class": "is_phishing = 1 (raw label = 0)",
        "raw_label_meanings": RAW_LABEL_MEANINGS,
        "target_label_meanings": TARGET_LABEL_MEANINGS,
        "source_row_id_meaning": "Zero-based row position in the original CSV before deduplication.",
        "label_distribution": {
            "sample": _distribution(sample[label_column]),
            "train": _distribution(train[label_column]),
            "test": _distribution(test[label_column]),
        },
        "scaling_applied": False,
        "scaler_interface": "Fit a new scaler on train[full_features] only during modeling; transform test afterward.",
    }
    if raw_label_column is not None:
        metadata["raw_label_distribution"] = {
            "sample": _distribution(sample[raw_label_column]),
            "train": _distribution(train[raw_label_column]),
            "test": _distribution(test[raw_label_column]),
        }
    return SplitResult(train=train, test=test, indices=indices, metadata=metadata)


def prepare_splits(
    frame: pd.DataFrame,
    label_column: str,
    full_features: List[str],
    sample_size: int,
    test_size: float,
    random_seed: int,
    raw_label_column: str = None,
) -> SplitResult:
    duplicate_rows = int(frame.duplicated(keep="first").sum())
    deduplicated = deduplicate_with_source_ids(frame)
    stratification_column = raw_label_column or label_column
    sample = stratified_sample(deduplicated, stratification_column, sample_size, random_seed)
    result = split_sample(
        sample, label_column, full_features, test_size, random_seed, raw_label_column
    )
    result.metadata.update(
        {
            "rows_before_deduplication": int(len(frame)),
            "fully_duplicate_rows_removed": duplicate_rows,
            "rows_after_deduplication": int(len(deduplicated)),
        }
    )
    return result


def _validate_splits(
    sample: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    indices: pd.DataFrame,
) -> None:
    train_ids = set(train[SOURCE_ROW_ID])
    test_ids = set(test[SOURCE_ROW_ID])
    sample_ids = set(sample[SOURCE_ROW_ID])
    if train_ids & test_ids:
        raise RuntimeError("Train/test source row IDs overlap.")
    if train_ids | test_ids != sample_ids:
        raise RuntimeError("Train/test source row IDs do not reconstruct the sample.")
    if len(indices) != len(sample) or indices[SOURCE_ROW_ID].duplicated().any():
        raise RuntimeError("Split index file is incomplete or contains duplicates.")
    if train[SOURCE_ROW_ID].duplicated().any() or test[SOURCE_ROW_ID].duplicated().any():
        raise RuntimeError("A split contains duplicate source row IDs.")
