from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from .config import (
    IDENTIFIER_COLUMNS,
    RAW_STRING_COLUMNS,
    URL_BEHAVIOR_COLUMNS,
    URL_REVIEW_REASONS,
    URL_STRUCTURE_EXACT,
    WEBPAGE_TITLE_FEATURES,
)
from .labels import RAW_LABEL_MEANINGS, TARGET_LABEL_MEANINGS


@dataclass
class FeatureSelection:
    label_column: str
    raw_label_column: str
    full_features: List[str]
    url_only_features: List[str]
    excluded_from_all: Dict[str, str]
    excluded_from_url_only: Dict[str, str]
    manual_review: Dict[str, str]
    table: pd.DataFrame

    def as_dict(self) -> dict:
        return {
            "label_column": self.label_column,
            "raw_label_column": self.raw_label_column,
            "label_semantics": {
                "raw_label": {str(key): value for key, value in RAW_LABEL_MEANINGS.items()},
                "is_phishing": {str(key): value for key, value in TARGET_LABEL_MEANINGS.items()},
                "transformation": "is_phishing = 1 - raw label; positive class 1 = Phishing",
            },
            "full_features": self.full_features,
            "url_only_features": self.url_only_features,
            "excluded_from_all_features": self.excluded_from_all,
            "excluded_from_url_only_features": self.excluded_from_url_only,
            "manual_review": self.manual_review,
            "notes": {
                "full_features": (
                    "Numeric/boolean predictors only; labels, identifiers, raw strings, "
                    "and other non-numeric columns are excluded conservatively."
                ),
                "url_only_features": (
                    "URL lexical/structure features selected by actual column names. "
                    "Redirect behavior and webpage-title-derived scores are excluded."
                ),
            },
        }


def normalize_column_name(column: str) -> str:
    return re.sub(r"[^a-z0-9]", "", column.casefold())


def _all_feature_exclusion(
    column: str, series: pd.Series, label_column: str, raw_label_column: str
) -> str:
    normalized = normalize_column_name(column)
    if column == label_column:
        return "binary_target_retained_separately"
    if column == raw_label_column:
        return "raw_label_retained_for_provenance"
    if normalized in IDENTIFIER_COLUMNS:
        return "non_predictive_identifier"
    if normalized in RAW_STRING_COLUMNS:
        return "raw_string_or_identifier"
    if not (
        pd.api.types.is_numeric_dtype(series.dtype)
        or pd.api.types.is_bool_dtype(series.dtype)
    ):
        return "non_numeric_column_requires_encoding_review"
    return ""


def _url_only_exclusion(column: str) -> str:
    normalized = normalize_column_name(column)
    if normalized in WEBPAGE_TITLE_FEATURES:
        return "requires_webpage_title_content"
    if normalized in URL_BEHAVIOR_COLUMNS:
        return "redirect_behavior_not_pure_url_structure"
    if "url" in normalized or normalized in URL_STRUCTURE_EXACT:
        return ""
    return "not_identified_as_url_structure_or_lexical"


def select_features(
    frame: pd.DataFrame, label_column: str, raw_label_column: str
) -> FeatureSelection:
    full_features = []
    url_only_features = []
    excluded_from_all = {}
    excluded_from_url_only = {}
    manual_review = {}
    table_rows = []

    for column in frame.columns:
        all_reason = _all_feature_exclusion(
            column, frame[column], label_column, raw_label_column
        )
        in_full = not all_reason
        url_reason = _url_only_exclusion(column) if in_full else "not_in_full_features"
        in_url_only = in_full and not url_reason
        normalized = normalize_column_name(column)

        if in_full:
            full_features.append(column)
            if url_reason:
                excluded_from_url_only[column] = url_reason
        else:
            excluded_from_all[column] = all_reason
        if in_url_only:
            url_only_features.append(column)
        if normalized in URL_REVIEW_REASONS and column != label_column:
            manual_review[column] = URL_REVIEW_REASONS[normalized]

        table_rows.append(
            {
                "column": column,
                "dtype": str(frame[column].dtype),
                "in_full_features": in_full,
                "in_url_only_features": in_url_only,
                "all_feature_exclusion_reason": all_reason,
                "url_only_exclusion_reason": url_reason if in_full else "",
                "manual_review_reason": manual_review.get(column, ""),
            }
        )

    if not full_features:
        raise ValueError("No numeric predictive features remain after exclusions.")
    if not url_only_features:
        raise ValueError("No URL-only features matched; review the column classification.")

    return FeatureSelection(
        label_column=label_column,
        raw_label_column=raw_label_column,
        full_features=full_features,
        url_only_features=url_only_features,
        excluded_from_all=excluded_from_all,
        excluded_from_url_only=excluded_from_url_only,
        manual_review=manual_review,
        table=pd.DataFrame(table_rows),
    )
