from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import pandas as pd

from .config import RANDOM_SEED, SOURCE_ROW_ID
from .supervised_data import FEATURE_SET_NAMES, SupervisedInputs, load_supervised_inputs
from .supervised_evaluation import (
    build_feature_set_comparison,
    build_prediction_frame,
    classification_metrics,
    linear_prediction_diagnostics,
    predict_model_scores,
)
from .supervised_models import (
    LOGISTIC_REGRESSION,
    MODEL_NAMES,
    fit_supervised_model,
    logistic_coefficient_table,
)
from .supervised_outputs import save_supervised_outputs
from .supervised_preprocessing import fit_feature_preprocessing


@dataclass
class SupervisedResult:
    inputs: SupervisedInputs
    preprocessors: dict
    fitted_models: dict
    predictions: dict
    comparison: pd.DataFrame
    feature_set_comparison: pd.DataFrame
    coefficients: pd.DataFrame
    linear_diagnostics: pd.DataFrame
    training_metadata: dict
    summary: dict
    output_files: List[Path]


def _log(message: str, enabled: bool) -> None:
    if enabled:
        print(message, flush=True)


def _best_model(comparison: pd.DataFrame, metric: str) -> dict:
    row = comparison.loc[comparison[metric].idxmax()]
    return {
        "feature_set": row["feature_set"],
        "model": row["model"],
        metric: float(row[metric]),
        "f1": float(row["f1"]),
        "roc_auc": float(row["roc_auc"]),
        "fn": int(row["fn"]),
        "fp": int(row["fp"]),
    }


def run_supervised_pipeline(
    project_root: Union[str, Path] = ".",
    random_seed: int = RANDOM_SEED,
    logistic_max_iter: int = 2_000,
    svm_c: float = 1.0,
    svm_cache_size: float = 1_024,
    svm_max_iter: int = -1,
    top_coefficients: int = 15,
    progress: bool = False,
) -> SupervisedResult:
    if logistic_max_iter <= 0 or svm_c <= 0 or svm_cache_size <= 0:
        raise ValueError("logistic_max_iter, svm_c, and svm_cache_size must be positive.")
    if svm_max_iter == 0 or svm_max_iter < -1 or top_coefficients <= 0:
        raise ValueError("svm_max_iter must be -1 or positive; top_coefficients must be positive.")

    inputs = load_supervised_inputs(project_root)
    y_train = inputs.train[inputs.label_column].to_numpy(dtype=int)
    y_test = inputs.test[inputs.label_column].to_numpy(dtype=int)
    source_row_ids = inputs.test[SOURCE_ROW_ID].to_numpy()
    preprocessors = {}
    fitted_models = {}
    predictions = {}
    comparison_rows = []
    coefficient_frames = []
    linear_rows = []
    run_metadata = []

    for feature_set_name in FEATURE_SET_NAMES:
        features = inputs.feature_sets[feature_set_name]
        _log("Preprocessing {} ({} features), fit on train only...".format(feature_set_name, len(features)), progress)
        preprocessing = fit_feature_preprocessing(
            inputs.train, inputs.test, features, feature_set_name
        )
        preprocessors[feature_set_name] = preprocessing
        for model_name in MODEL_NAMES:
            _log(
                "Fitting {} / {} on {:,} train rows...".format(
                    feature_set_name, model_name, len(inputs.train)
                ),
                progress,
            )
            fitted = fit_supervised_model(
                model_name=model_name,
                train_x=preprocessing.train,
                train_y=y_train,
                random_seed=random_seed,
                logistic_max_iter=logistic_max_iter,
                svm_c=svm_c,
                svm_cache_size=svm_cache_size,
                svm_max_iter=svm_max_iter,
            )
            started = time.perf_counter()
            output = predict_model_scores(model_name, fitted.model, preprocessing.test)
            prediction_seconds = time.perf_counter() - started
            prediction_frame = build_prediction_frame(source_row_ids, y_test, output)
            metrics = classification_metrics(y_test, output)
            metrics.update(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "feature_count": len(features),
                    "train_rows": len(inputs.train),
                    "test_rows": len(inputs.test),
                    "fit_seconds": float(fitted.fit_seconds),
                    "prediction_seconds": float(prediction_seconds),
                }
            )
            comparison_rows.append(metrics)
            fitted_models[(feature_set_name, model_name)] = fitted.model
            predictions[(feature_set_name, model_name)] = prediction_frame
            run_metadata.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "fit_seconds": float(fitted.fit_seconds),
                    "prediction_seconds": float(prediction_seconds),
                    "details": fitted.metadata,
                }
            )
            if model_name == LOGISTIC_REGRESSION:
                coefficient_frames.append(
                    logistic_coefficient_table(fitted.model, features, feature_set_name)
                )
            if model_name == "linear_regression":
                linear_rows.append(
                    linear_prediction_diagnostics(prediction_frame, feature_set_name)
                )
            _log(
                "  finished in {:.2f}s; F1={:.5f}, ROC-AUC={:.5f}".format(
                    fitted.fit_seconds, metrics["f1"], metrics["roc_auc"]
                ),
                progress,
            )

    comparison = pd.DataFrame(comparison_rows)
    leading = ["feature_set", "model", "feature_count", "train_rows", "test_rows"]
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "score_type",
        "threshold",
        "fit_seconds",
        "prediction_seconds",
    ]
    comparison = comparison[leading + metric_columns]
    feature_set_comparison = build_feature_set_comparison(comparison)
    coefficients = pd.concat(coefficient_frames, ignore_index=True)
    linear_diagnostics = pd.DataFrame(linear_rows)
    training_metadata = {
        "random_seed": random_seed,
        "dataset_sha256": inputs.feature_config.get("dataset_sha256"),
        "label_column": inputs.label_column,
        "raw_label_column": inputs.feature_config.get("raw_label_column"),
        "positive_class": "is_phishing = 1 (raw label = 0); legitimate = 0",
        "model_parameters": {
            "linear_regression": {"threshold": 0.5},
            "logistic_regression": {
                "solver": "lbfgs",
                "C": 1.0,
                "max_iter": logistic_max_iter,
                "threshold": 0.5,
            },
            "nonlinear_svm_rbf": {
                "kernel": "rbf",
                "C": svm_c,
                "gamma": "scale",
                "probability": False,
                "cache_size_mb": svm_cache_size,
                "max_iter": svm_max_iter,
            },
        },
        "runs": run_metadata,
    }
    summary = {
        "dataset_sha256": inputs.feature_config.get("dataset_sha256"),
        "positive_class": "is_phishing = 1 (raw label = 0); legitimate = 0",
        "best_by_f1": _best_model(comparison, "f1"),
        "best_by_roc_auc": _best_model(comparison, "roc_auc"),
        "linear_regression_out_of_range": linear_diagnostics.to_dict(orient="records"),
        "feature_set_tradeoffs": feature_set_comparison[
            feature_set_comparison["metric"].isin(["f1", "roc_auc", "fn", "fp"])
        ].to_dict(orient="records"),
        "interpretation_notes": [
            "Linear regression predictions are unbounded scores, not probabilities; threshold is 0.5.",
            "Logistic coefficients are on median-imputed, train-standardized features; positive values increase phishing log-odds.",
            "RBF SVM ROC-AUC uses decision scores without probability calibration.",
            "FN means missed phishing; FP means legitimate sites incorrectly classified as phishing.",
        ],
    }

    result = SupervisedResult(
        inputs=inputs,
        preprocessors=preprocessors,
        fitted_models=fitted_models,
        predictions=predictions,
        comparison=comparison,
        feature_set_comparison=feature_set_comparison,
        coefficients=coefficients,
        linear_diagnostics=linear_diagnostics,
        training_metadata=training_metadata,
        summary=summary,
        output_files=[],
    )
    result.output_files = save_supervised_outputs(result, top_coefficients)
    return result
