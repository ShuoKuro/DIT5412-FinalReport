from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .labels import RAW_LABEL_MEANINGS, TARGET_COLUMN, TARGET_LABEL_MEANINGS


@dataclass
class AuditResult:
    summary: dict
    columns: pd.DataFrame
    numeric: pd.DataFrame
    labels: pd.DataFrame


def audit_columns(frame: pd.DataFrame) -> pd.DataFrame:
    missing = frame.isna().sum()
    rows = []
    for column in frame.columns:
        series = frame[column]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "non_missing_count": int(series.notna().sum()),
                "missing_count": int(missing[column]),
                "missing_pct": float(missing[column] / len(frame) * 100),
                "n_unique": int(series.nunique(dropna=True)),
                "is_numeric": bool(pd.api.types.is_numeric_dtype(series.dtype)),
            }
        )
    return pd.DataFrame(rows)


def audit_labels(labels: pd.Series, column_name: str, meanings: dict) -> pd.DataFrame:
    counts = labels.value_counts(dropna=False).sort_index()
    return pd.DataFrame(
        {
            "column": column_name,
            "label": counts.index.astype(str),
            "class_name": [meanings[int(label)] for label in counts.index],
            "count": counts.to_numpy(dtype=int),
            "percentage": counts.to_numpy(dtype=float) / len(labels) * 100,
        }
    )


def _range_rule(column: str, label_column: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", column.casefold())
    if (
        column == label_column
        or normalized.startswith(("is", "has"))
        or normalized in {"bank", "pay", "crypto", "robots"}
    ):
        return "binary_0_1"
    if "ratio" in normalized or "prob" in normalized:
        return "range_0_1"
    if (
        normalized.startswith("noof")
        or "length" in normalized
        or normalized == "lineofcode"
    ):
        return "non_negative"
    return "none"


def audit_numeric(frame: pd.DataFrame, label_column: str) -> pd.DataFrame:
    numeric_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
    ]
    rows = []
    for column in numeric_columns:
        values = frame[column].to_numpy(dtype=float, na_value=np.nan)
        finite_values = pd.Series(values[np.isfinite(values)], dtype=float)
        negative_count = int((values < 0).sum())
        infinite_count = int(np.isinf(values).sum())

        if finite_values.empty:
            statistics = {
                key: np.nan
                for key in ("min", "p01", "q1", "median", "q3", "p99", "max", "mean", "std")
            }
            lower_fence = np.nan
            upper_fence = np.nan
            iqr_extreme_count = 0
        else:
            q1 = float(finite_values.quantile(0.25))
            q3 = float(finite_values.quantile(0.75))
            iqr = q3 - q1
            lower_fence = q1 - 3 * iqr
            upper_fence = q3 + 3 * iqr
            iqr_extreme_count = (
                int(((finite_values < lower_fence) | (finite_values > upper_fence)).sum())
                if iqr > 0
                else 0
            )
            statistics = {
                "min": float(finite_values.min()),
                "p01": float(finite_values.quantile(0.01)),
                "q1": q1,
                "median": float(finite_values.median()),
                "q3": q3,
                "p99": float(finite_values.quantile(0.99)),
                "max": float(finite_values.max()),
                "mean": float(finite_values.mean()),
                "std": float(finite_values.std()),
            }

        rule = _range_rule(column, label_column)
        if rule == "binary_0_1":
            range_violation_count = int((~finite_values.isin([0, 1])).sum())
        elif rule == "range_0_1":
            range_violation_count = int(
                ((finite_values < 0) | (finite_values > 1)).sum()
            )
        elif rule == "non_negative":
            range_violation_count = int((finite_values < 0).sum())
        else:
            range_violation_count = 0

        rows.append(
            {
                "column": column,
                "range_rule": rule,
                "range_violation_count": range_violation_count,
                "negative_count": negative_count,
                "infinite_count": infinite_count,
                "iqr_extreme_count": iqr_extreme_count,
                "iqr_lower_fence": lower_fence,
                "iqr_upper_fence": upper_fence,
                **statistics,
            }
        )
    return pd.DataFrame(rows)


def audit_dataset(
    frame: pd.DataFrame,
    label_column: str,
    source_path: Path,
    dataset_sha256: str,
    archive_member: Optional[str] = None,
    modeling_target: Optional[pd.Series] = None,
) -> AuditResult:
    columns = audit_columns(frame)
    raw_labels = audit_labels(frame[label_column], label_column, RAW_LABEL_MEANINGS)
    if modeling_target is not None:
        target_labels = audit_labels(modeling_target, TARGET_COLUMN, TARGET_LABEL_MEANINGS)
        labels = pd.concat([raw_labels, target_labels], ignore_index=True)
        target_distribution = target_labels.drop(columns="column").to_dict(orient="records")
    else:
        labels = raw_labels
        target_distribution = raw_labels.drop(columns="column").to_dict(orient="records")
    numeric = audit_numeric(frame, label_column)
    duplicate_count = int(frame.duplicated(keep="first").sum())
    missing_by_column = {
        row.column: int(row.missing_count)
        for row in columns.itertuples()
        if row.missing_count > 0
    }

    def columns_with(condition: pd.Series) -> list:
        if numeric.empty:
            return []
        return numeric.loc[condition, "column"].tolist()

    summary = {
        "source_path": str(source_path),
        "archive_member": archive_member,
        "dataset_sha256": dataset_sha256,
        "shape": {"rows": int(len(frame)), "columns": int(len(frame.columns))},
        "column_names": frame.columns.tolist(),
        "dtypes": {column: str(frame[column].dtype) for column in frame.columns},
        "raw_label_column": label_column,
        "label_column": TARGET_COLUMN if modeling_target is not None else label_column,
        "label_semantics": {
            "raw_label": {str(key): value for key, value in RAW_LABEL_MEANINGS.items()},
            "is_phishing": {str(key): value for key, value in TARGET_LABEL_MEANINGS.items()},
            "transformation": "is_phishing = 1 - raw label; positive class 1 = Phishing",
        },
        "raw_label_distribution": raw_labels.drop(columns="column").to_dict(orient="records"),
        "label_distribution": target_distribution,
        "total_missing_cells": int(frame.isna().sum().sum()),
        "rows_with_missing": int(frame.isna().any(axis=1).sum()),
        "missing_by_column": missing_by_column,
        "fully_duplicate_rows": duplicate_count,
        "numeric_anomaly_screening": {
            "note": (
                "Flags are diagnostics only. IQR extremes use 3 x IQR and are not "
                "automatically removed. Range rules are inferred from column names."
            ),
            "columns_with_range_violations": columns_with(
                numeric["range_violation_count"] > 0
            )
            if not numeric.empty
            else [],
            "columns_with_negative_values": columns_with(numeric["negative_count"] > 0)
            if not numeric.empty
            else [],
            "columns_with_infinite_values": columns_with(numeric["infinite_count"] > 0)
            if not numeric.empty
            else [],
            "columns_with_iqr_extremes": columns_with(numeric["iqr_extreme_count"] > 0)
            if not numeric.empty
            else [],
        },
    }
    return AuditResult(summary=summary, columns=columns, numeric=numeric, labels=labels)
