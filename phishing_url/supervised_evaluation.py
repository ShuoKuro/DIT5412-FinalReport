from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import SOURCE_ROW_ID
from .supervised_models import LINEAR_REGRESSION, LOGISTIC_REGRESSION, NONLINEAR_SVM

CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")
CONFUSION_METRICS = ("tn", "fp", "fn", "tp")


def predict_model_scores(model_name: str, model: object, test_x: np.ndarray) -> dict:
    if model_name == LINEAR_REGRESSION:
        scores = np.asarray(model.predict(test_x), dtype=float)
        predictions = (scores >= 0.5).astype(int)
        return {
            "scores": scores,
            "predictions": predictions,
            "score_type": "continuous_linear_prediction",
            "threshold": 0.5,
            "extra_columns": {"linear_prediction": scores},
        }
    if model_name == LOGISTIC_REGRESSION:
        probabilities = np.asarray(model.predict_proba(test_x)[:, 1], dtype=float)
        predictions = (probabilities >= 0.5).astype(int)
        return {
            "scores": probabilities,
            "predictions": predictions,
            "score_type": "phishing_probability",
            "threshold": 0.5,
            "extra_columns": {"probability": probabilities},
        }
    if model_name == NONLINEAR_SVM:
        scores = np.asarray(model.decision_function(test_x), dtype=float)
        predictions = (scores >= 0).astype(int)
        return {
            "scores": scores,
            "predictions": predictions,
            "score_type": "svm_decision_function",
            "threshold": 0.0,
            "extra_columns": {"decision_score": scores},
        }
    raise ValueError("Unknown model: {}".format(model_name))


def build_prediction_frame(
    source_row_ids: np.ndarray,
    y_true: np.ndarray,
    output: dict,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            SOURCE_ROW_ID: source_row_ids,
            "y_true": np.asarray(y_true, dtype=int),
            "y_pred": np.asarray(output["predictions"], dtype=int),
            "score": np.asarray(output["scores"], dtype=float),
        }
    )
    for column, values in output["extra_columns"].items():
        frame[column] = values
    return frame


def classification_metrics(y_true: np.ndarray, output: dict) -> dict:
    predictions = output["predictions"]
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, output["scores"])),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "score_type": output["score_type"],
        "threshold": float(output["threshold"]),
    }


def linear_prediction_diagnostics(
    predictions: pd.DataFrame,
    feature_set_name: str,
) -> dict:
    values = predictions["linear_prediction"]
    below = values < 0
    above = values > 1
    total = len(values)
    return {
        "feature_set": feature_set_name,
        "test_rows": int(total),
        "below_0_count": int(below.sum()),
        "below_0_percentage": float(below.mean() * 100),
        "above_1_count": int(above.sum()),
        "above_1_percentage": float(above.mean() * 100),
        "outside_0_1_count": int((below | above).sum()),
        "outside_0_1_percentage": float((below | above).mean() * 100),
        "prediction_min": float(values.min()),
        "prediction_max": float(values.max()),
        "prediction_mean": float(values.mean()),
        "prediction_std": float(values.std()),
        "classification_threshold": 0.5,
    }


def build_feature_set_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in comparison["model"].drop_duplicates():
        model_rows = comparison[comparison["model"] == model_name].set_index("feature_set")
        full = model_rows.loc["full_features"]
        url_only = model_rows.loc["url_only_features"]
        for metric in CLASSIFICATION_METRICS + CONFUSION_METRICS:
            delta = float(full[metric] - url_only[metric])
            rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "full_features": float(full[metric]),
                    "url_only_features": float(url_only[metric]),
                    "delta_full_minus_url_only": delta,
                    "direction": (
                        "lower_is_better"
                        if metric in {"fp", "fn"}
                        else "higher_is_better"
                    ),
                }
            )
    return pd.DataFrame(rows)
