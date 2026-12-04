from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC

LINEAR_REGRESSION = "linear_regression"
LOGISTIC_REGRESSION = "logistic_regression"
NONLINEAR_SVM = "nonlinear_svm_rbf"
MODEL_NAMES = (LINEAR_REGRESSION, LOGISTIC_REGRESSION, NONLINEAR_SVM)
MODEL_DISPLAY_NAMES = {
    LINEAR_REGRESSION: "Linear Regression",
    LOGISTIC_REGRESSION: "Logistic Regression",
    NONLINEAR_SVM: "Nonlinear SVM (RBF)",
}


@dataclass
class FittedModel:
    model: object
    fit_seconds: float
    metadata: dict


def fit_supervised_model(
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    random_seed: int,
    logistic_max_iter: int,
    svm_c: float,
    svm_cache_size: float,
    svm_max_iter: int,
) -> FittedModel:
    if model_name == LINEAR_REGRESSION:
        model = LinearRegression()
    elif model_name == LOGISTIC_REGRESSION:
        model = LogisticRegression(
            solver="lbfgs",
            C=1.0,
            max_iter=logistic_max_iter,
            random_state=random_seed,
        )
    elif model_name == NONLINEAR_SVM:
        model = SVC(
            kernel="rbf",
            C=svm_c,
            gamma="scale",
            probability=False,
            cache_size=svm_cache_size,
            max_iter=svm_max_iter,
            random_state=random_seed,
        )
    else:
        raise ValueError("Unknown model: {}".format(model_name))

    started = time.perf_counter()
    model.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - started
    metadata = {}
    if model_name == LOGISTIC_REGRESSION:
        metadata["iterations"] = np.asarray(model.n_iter_).astype(int).tolist()
    elif model_name == NONLINEAR_SVM:
        metadata.update(
            {
                "probability_calibration": False,
                "score_type": "decision_function",
                "support_vectors_per_class": np.asarray(model.n_support_).astype(int).tolist(),
                "total_support_vectors": int(model.support_vectors_.shape[0]),
                "cache_size_mb": float(svm_cache_size),
                "C": float(svm_c),
                "gamma": "scale",
                "max_iter": int(svm_max_iter),
            }
        )
    return FittedModel(model=model, fit_seconds=fit_seconds, metadata=metadata)


def logistic_coefficient_table(
    model: LogisticRegression,
    features: list,
    feature_set_name: str,
) -> pd.DataFrame:
    coefficients = np.asarray(model.coef_)[0]
    table = pd.DataFrame(
        {
            "feature_set": feature_set_name,
            "feature": features,
            "coefficient": coefficients.astype(float),
            "abs_coefficient": np.abs(coefficients).astype(float),
            "direction": np.where(
                coefficients > 0,
                "higher_phishing_log_odds",
                np.where(coefficients < 0, "lower_phishing_log_odds", "no_effect"),
            ),
            "scale": "median-imputed, train-standardized feature",
        }
    )
    table = table.sort_values(
        ["abs_coefficient", "feature"], ascending=[False, True]
    ).reset_index(drop=True)
    table["magnitude_rank"] = np.arange(1, len(table) + 1)
    return table
