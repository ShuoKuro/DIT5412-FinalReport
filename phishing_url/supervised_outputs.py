from __future__ import annotations

from typing import TYPE_CHECKING, List
from pathlib import Path

from .reports import write_csv, write_json
from .supervised_data import FEATURE_SET_NAMES
from .supervised_plots import (
    plot_confusion_matrices,
    plot_logistic_coefficients,
    plot_roc_curves,
)

if TYPE_CHECKING:
    from .supervised_pipeline import SupervisedResult


def save_supervised_outputs(result: "SupervisedResult", top_coefficients: int) -> List[Path]:
    root = result.inputs.project_root
    models_dir = root / "artifacts" / "models"
    evaluation_dir = root / "artifacts" / "evaluation"
    output_files = [
        write_json(
            models_dir / "preprocessing_metadata.json",
            {name: result.preprocessors[name].metadata for name in FEATURE_SET_NAMES},
        ),
        write_json(models_dir / "model_training_metadata.json", result.training_metadata),
        write_csv(result.coefficients, models_dir / "logistic_coefficients.csv"),
        plot_logistic_coefficients(
            result.coefficients,
            top_coefficients,
            models_dir / "logistic_coefficients.png",
        ),
        write_csv(
            result.linear_diagnostics,
            models_dir / "linear_prediction_diagnostics.csv",
        ),
    ]
    for (feature_set_name, model_name), frame in result.predictions.items():
        output_files.append(
            write_csv(
                frame,
                models_dir
                / "predictions"
                / "{}__{}_predictions.csv".format(feature_set_name, model_name),
            )
        )
    output_files.extend(
        [
            write_csv(result.comparison, evaluation_dir / "model_comparison.csv"),
            write_csv(
                result.feature_set_comparison,
                evaluation_dir / "feature_set_comparison.csv",
            ),
            write_csv(
                result.comparison[
                    ["feature_set", "model", "test_rows", "tn", "fp", "fn", "tp"]
                ],
                evaluation_dir / "confusion_matrices.csv",
            ),
            plot_confusion_matrices(
                result.comparison, evaluation_dir / "confusion_matrices.png"
            ),
            plot_roc_curves(
                result.predictions,
                result.comparison,
                evaluation_dir / "roc_curves.png",
            ),
            write_json(evaluation_dir / "evaluation_summary.json", result.summary),
        ]
    )
    return output_files
