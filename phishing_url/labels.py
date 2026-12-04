from __future__ import annotations

import pandas as pd

from .config import LABEL_CANDIDATES

TARGET_COLUMN = "is_phishing"
RAW_LABEL_MEANINGS = {0: "Phishing", 1: "Legitimate"}
TARGET_LABEL_MEANINGS = {0: "Legitimate", 1: "Phishing"}


def _coerce_values(series: pd.Series, string_mapping: dict) -> pd.Series:
    if series.isna().any():
        raise ValueError(
            "Target column {!r} contains {} missing values.".format(
                series.name, int(series.isna().sum())
            )
        )
    if pd.api.types.is_bool_dtype(series.dtype):
        normalized = series.astype("int8")
    elif pd.api.types.is_numeric_dtype(series.dtype):
        values = set(series.unique())
        if values != {0, 1}:
            raise ValueError(
                "Numeric target column {!r} must contain exactly 0 and 1; found {}.".format(
                    series.name, sorted(values)
                )
            )
        normalized = pd.to_numeric(series, errors="raise").astype("int8")
    else:
        values = {str(value).strip().casefold() for value in series.unique()}
        if values == {"0", "1"}:
            normalized = pd.to_numeric(series, errors="raise").astype("int8")
        elif set(values).issubset(set(string_mapping)) and len(values) == 2:
            normalized = series.map(
                lambda value: string_mapping[str(value).strip().casefold()]
            ).astype("int8")
        else:
            raise ValueError(
                "Target column {!r} has unsupported values {}.".format(
                    series.name, sorted(values)
                )
            )
    if normalized.nunique() != 2:
        raise ValueError("Target column {!r} is not binary.".format(series.name))
    return normalized


def coerce_binary_label(series: pd.Series) -> pd.Series:
    """Validate the modeling target: 0 = Legitimate, 1 = Phishing."""
    normalized = _coerce_values(
        series, {"legitimate": 0, "phishing": 1, "benign": 0}
    )
    normalized.name = series.name
    return normalized


def coerce_raw_label(series: pd.Series) -> pd.Series:
    """Validate the official raw label: 0 = Phishing, 1 = Legitimate."""
    normalized = _coerce_values(
        series, {"legitimate": 1, "phishing": 0, "benign": 1}
    )
    normalized.name = series.name
    return normalized


def make_is_phishing_target(raw_labels: pd.Series) -> pd.Series:
    target = (1 - coerce_raw_label(raw_labels)).astype("int8")
    target.name = TARGET_COLUMN
    return target


def validate_target_raw_consistency(
    frame: pd.DataFrame, raw_label_column: str, target_column: str
) -> None:
    raw = coerce_raw_label(frame[raw_label_column])
    target = coerce_binary_label(frame[target_column])
    expected = make_is_phishing_target(raw)
    if not target.reset_index(drop=True).equals(expected.reset_index(drop=True)):
        raise ValueError(
            "{} must equal 1 - {} so positive class 1 always means Phishing.".format(
                target_column, raw_label_column
            )
        )


def resolve_label_column(frame: pd.DataFrame) -> str:
    columns_by_normalized_name = {
        column.strip().casefold(): column for column in frame.columns
    }
    for candidate in LABEL_CANDIDATES:
        if candidate in columns_by_normalized_name:
            column = columns_by_normalized_name[candidate]
            coerce_raw_label(frame[column])
            return column
    raise ValueError(
        "No explicit binary raw label was found. Expected one of: {}.".format(
            ", ".join(LABEL_CANDIDATES)
        )
    )
