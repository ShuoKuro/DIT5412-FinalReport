from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Union

import nbformat as nbf

from . import report_markdown

NOTEBOOK_FILENAME = "Phishing_URL_Detection_Final_Report.ipynb"
WORD_PATTERN = re.compile(r"\b[A-Za-z]+(?:['’-][A-Za-z]+)*\b")
MAX_CODE_LINE_LENGTH = 88


def count_notebook_markdown_words(path: Union[str, Path]) -> int:
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    text = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "markdown"
    )
    return len(WORD_PATTERN.findall(text))


def build_notebook(project_root: Union[str, Path] = ".") -> Path:
    root = Path(project_root).resolve()
    notebook = nbf.v4.new_notebook()
    notebook["metadata"].update(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.9"},
        }
    )

    def add_markdown(text):
        notebook["cells"].append(nbf.v4.new_markdown_cell(text))

    def add_code(text):
        notebook["cells"].append(nbf.v4.new_code_cell(text))

    add_markdown(report_markdown.TITLE)
    add_markdown(report_markdown.RESEARCH)
    add_markdown(report_markdown.SETUP)
    add_code(
        """import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

from phishing_url.pipeline import run_pipeline
from phishing_url.stage2_pipeline import run_stage2_pipeline
from phishing_url.supervised_pipeline import run_supervised_pipeline
from phishing_url.final_reference import (
    load_frozen_reference,
    validate_stage1,
    validate_stage2,
    validate_stage3,
)
from phishing_url.final_notebook import count_notebook_markdown_words
from phishing_url.final_assets import (
    create_class_distribution_plot,
    create_linear_out_of_range_plot,
    create_model_f1_plot,
)

PROJECT_ROOT = Path.cwd().resolve()
NOTEBOOK_PATH = PROJECT_ROOT / "Phishing_URL_Detection_Final_Report.ipynb"
DATA_PATH = PROJECT_ROOT / "data" / "phiusiil.zip"
REFERENCE = load_frozen_reference(PROJECT_ROOT)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 180)


def show_artifact(relative_path, width=900):
    display(Image(filename=str(PROJECT_ROOT / relative_path), width=width))


def show_table(frame, caption, formats=None):
    styled = frame.style.hide(axis="index").set_caption(caption)
    if formats:
        styled = styled.format(formats, na_rep="—")
    else:
        styled = styled.format(na_rep="—")
    display(styled)
"""
    )

    add_markdown(report_markdown.DATA)
    add_code(
        """stage1 = run_pipeline(project_root=PROJECT_ROOT, data_path=DATA_PATH)
validate_stage1(stage1, REFERENCE)

shape = stage1.audit.summary["shape"]
audit = stage1.audit.summary
split = stage1.split.metadata
audit_overview = pd.DataFrame([
    {"measure": "Full rows", "value": shape["rows"]},
    {"measure": "Full columns", "value": shape["columns"]},
    {"measure": "Missing cells", "value": audit["total_missing_cells"]},
    {"measure": "Exact duplicate rows", "value": audit["fully_duplicate_rows"]},
    {"measure": "Deduplicated rows", "value": split["rows_after_deduplication"]},
    {"measure": "Modeling sample", "value": split["sample_rows"]},
    {"measure": "Train rows", "value": split["train_rows"]},
    {"measure": "Test rows", "value": split["test_rows"]},
])
show_table(
    audit_overview,
    "Table 1. Dataset and split audit overview "
    "(Full Dataset Audit, n = 235,795; modeling sample n = 30,000)",
)
show_table(
    stage1.audit.labels,
    "Table 2. Modeling-target class distribution "
    "(Full Dataset Audit, n = 235,795)",
    {"percentage": "{:.4f}%"},
)
iqr_display = stage1.audit.numeric.loc[
    stage1.audit.numeric["iqr_extreme_count"] > 0,
    [
        "column", "iqr_extreme_count", "min", "median", "max",
        "iqr_upper_fence",
    ],
].sort_values("iqr_extreme_count", ascending=False)
iqr_display = iqr_display.rename(columns={
    "column": "Feature",
    "iqr_extreme_count": "3xIQR Flagged",
    "min": "Min",
    "median": "Median",
    "max": "Max",
    "iqr_upper_fence": "Upper Fence",
})
assert len(iqr_display) == 16
show_table(
    iqr_display,
    "Table 3. Numeric columns flagged by 3xIQR "
    "(Full Dataset Audit, n = 235,795; Retained for Analysis)",
    {
        "3xIQR Flagged": "{:,.0f}",
        "Min": "{:,.4f}",
        "Median": "{:,.4f}",
        "Max": "{:,.4f}",
        "Upper Fence": "{:,.4f}",
    },
)
"""
    )

    add_markdown(report_markdown.LEAKAGE)
    add_code(
        """feature_summary = pd.DataFrame([
    {
        "representation": "full_features",
        "predictors": len(stage1.features.full_features),
        "role": "URL and webpage-derived numeric predictors",
    },
    {
        "representation": "url_only_features",
        "predictors": len(stage1.features.url_only_features),
        "role": "URL structure, lexical composition, and related scores",
    },
])
show_table(
    feature_summary,
    "Table 4. Predictor representations "
    "(Full Dataset Audit, n = 235,795; 50 full / 22 URL-only features)",
)
source_overlap = len(
    set(stage1.split.train["_source_row_id"])
    & set(stage1.split.test["_source_row_id"])
)
reproducibility = pd.DataFrame([
    {"measure": "Local dataset", "value": "data/phiusiil.zip"},
    {
        "measure": "Frozen dataset SHA-256",
        "value": REFERENCE["dataset_sha256"],
    },
    {"measure": "Random seed", "value": stage1.split.metadata["random_seed"]},
    {"measure": "Train/test source IDs overlap", "value": source_overlap},
    {
        "measure": "Raw string/identifier columns excluded",
        "value": "FILENAME, URL, Domain, TLD, Title",
    },
    {
        "measure": "Raw label retained separately",
        "value": "label (1 = Legitimate; 0 = Phishing)",
    },
    {
        "measure": "Modeling target retained separately",
        "value": "is_phishing (1 = Phishing; 0 = Legitimate)",
    },
    {
        "measure": "Frozen-reference enforcement",
        "value": "Silent hard assertions in Stages 1, 2, and 3",
    },
])
show_table(
    reproducibility,
    "Table 5. Reproducibility and leakage controls "
    "(Full audit n = 235,795; Train only n = 24,000; Test set n = 6,000)",
)
"""
    )

    add_markdown(report_markdown.EDA)
    add_code(
        """stage2 = run_stage2_pipeline(project_root=PROJECT_ROOT)
validate_stage2(stage2, REFERENCE)

effect_columns = [
    "feature", "legitimate_mean", "phishing_mean", "cohens_d",
    "risk_direction",
]
effects = stage2.eda.feature_effects[effect_columns].head(10)
effects = effects.rename(columns={
    "feature": "Feature",
    "legitimate_mean": "Legitimate mean",
    "phishing_mean": "Phishing mean",
    "cohens_d": "Cohen's d",
    "risk_direction": "Direction",
})
show_table(
    effects,
    "Table 6. Top class-effect sizes (Training Split Only, n = 24,000)",
    {
        "Legitimate mean": "{:.4f}",
        "Phishing mean": "{:.4f}",
        "Cohen's d": "{:.4f}",
    },
)
descriptive = stage2.eda.numeric_summary.set_index("feature").loc[
    stage2.eda.key_features,
    [
        "train_count", "train_mean", "train_std", "train_min",
        "train_q1", "train_median", "train_q3", "train_max",
    ],
].reset_index()
descriptive.columns = [
    "Feature", "count", "mean", "std", "min", "25%", "50%", "75%", "max",
]
show_table(
    descriptive,
    "Table 7. Key-feature descriptive statistics "
    "(Training Split Only, n = 24,000)",
    {
        "count": "{:,.0f}",
        "mean": "{:.4f}",
        "std": "{:.4f}",
        "min": "{:.4f}",
        "25%": "{:.4f}",
        "50%": "{:.4f}",
        "75%": "{:.4f}",
        "max": "{:.4f}",
    },
)
correlation_display = stage2.eda.high_correlation_pairs.rename(columns={
    "feature_1": "Feature 1",
    "feature_2": "Feature 2",
    "pearson_correlation": "r",
    "abs_correlation": "|r|",
})
show_table(
    correlation_display,
    "Table 8. Highly correlated feature pairs, |r| ≥ 0.85 "
    "(Training Split Only, n = 24,000)",
    {"r": "{:.4f}", "|r|": "{:.4f}"},
)
class_plot = create_class_distribution_plot(
    stage2.eda.class_distribution,
    PROJECT_ROOT / "artifacts" / "final_delivery" / "class_distribution.png",
)
display(Image(filename=str(class_plot), width=900))
"""
    )

    add_markdown(report_markdown.EDA_PLOTS)
    add_code(
        """show_artifact("artifacts/eda/key_feature_distributions.png")
show_artifact("artifacts/eda/class_boxplots.png")
show_artifact("artifacts/eda/correlation_heatmap.png")
"""
    )

    add_markdown(report_markdown.KMEANS)
    add_code(
        """k_columns = [
    "k", "inertia_sse", "inertia_reduction_pct", "silhouette",
    "elbow_distance",
]
k_display = stage2.evaluation.metrics[k_columns].rename(columns={
    "inertia_sse": "SSE",
    "inertia_reduction_pct": "SSE reduction %",
    "silhouette": "Silhouette",
    "elbow_distance": "Elbow dist.",
})
show_table(
    k_display,
    "Table 9. K-means candidate metrics (Training Split Only, n = 24,000)",
    {
        "SSE": "{:,.2f}",
        "SSE reduction %": "{:.4f}%",
        "Silhouette": "{:.6f}",
        "Elbow dist.": "{:.6f}",
    },
)
k_selection = pd.DataFrame([
    {"selection_rule": "Elbow k", "selected_value": stage2.evaluation.elbow_k},
    {
        "selection_rule": "Best Silhouette k",
        "selected_value": stage2.evaluation.silhouette_best_k,
    },
    {"selection_rule": "Selected k", "selected_value": stage2.selected_k},
])
show_table(
    k_selection,
    "Table 10. K-means selection summary (Training Split Only, n = 24,000)",
)
show_artifact("artifacts/kmeans/elbow.png")
show_artifact("artifacts/kmeans/silhouette.png")
"""
    )

    add_markdown(report_markdown.KMEANS_PROFILE)
    add_code(
        """risk_display = stage2.profiles.risk_rates.copy()
risk_display["train_phishing_rate"] *= 100
risk_display["test_phishing_rate"] *= 100
risk_display["sample_phishing_rate"] *= 100
risk_display = risk_display.rename(columns={
    "cluster": "Cluster",
    "train_count": "Train n",
    "train_phishing_rate": "Train %",
    "test_count": "Test n",
    "test_phishing_rate": "Test %",
    "sample_count": "Sample n",
    "sample_phishing_rate": "Sample %",
})
show_table(
    risk_display,
    "Table 11. Post-hoc cluster phishing rates "
    "(Train only n = 24,000; Test set n = 6,000; sample n = 30,000)",
    {"Train %": "{:.4f}%", "Test %": "{:.4f}%", "Sample %": "{:.4f}%"},
)
profile_features = [
    "URLSimilarityIndex", "HasSocialNet", "HasCopyrightInfo",
    "HasDescription", "NoOfDegitsInURL", "NoOfObfuscatedChar",
    "NoOfEqualsInURL", "NoOfOtherSpecialCharsInURL",
]
profile_means = stage2.profiles.raw_means[profile_features]
profile_means = profile_means.rename_axis("cluster").reset_index()
profile_means = profile_means.rename(columns={
    "cluster": "Cluster",
    "URLSimilarityIndex": "URL Sim.",
    "HasSocialNet": "Social",
    "HasCopyrightInfo": "Copyright",
    "HasDescription": "Description",
    "NoOfDegitsInURL": "URL digits",
    "NoOfObfuscatedChar": "Obfuscated",
    "NoOfEqualsInURL": "Equals",
    "NoOfOtherSpecialCharsInURL": "Special chars",
})
short_profile_names = list(profile_means.columns[1:])
show_table(
    profile_means,
    "Table 12. Cluster feature means on the unscaled predictors "
    "(Training Split Only, n = 24,000)",
    {feature: "{:.4f}" for feature in short_profile_names},
)
"""
    )

    add_markdown(report_markdown.LINEAR)
    add_code(
        """stage3 = run_supervised_pipeline(project_root=PROJECT_ROOT, progress=False)
validate_stage3(stage3, REFERENCE)

linear_display = stage3.linear_diagnostics[[
    "feature_set", "below_0_count", "below_0_percentage", "above_1_count",
    "above_1_percentage", "outside_0_1_count", "outside_0_1_percentage",
    "prediction_min", "prediction_max",
]]
linear_display = linear_display.rename(columns={
    "feature_set": "Features",
    "below_0_count": "<0 n",
    "below_0_percentage": "<0 %",
    "above_1_count": ">1 n",
    "above_1_percentage": ">1 %",
    "outside_0_1_count": "Out n",
    "outside_0_1_percentage": "Out %",
    "prediction_min": "Pred. min",
    "prediction_max": "Pred. max",
})
show_table(
    linear_display,
    "Table 13. Linear-regression out-of-range diagnostics "
    "(Test set n = 6,000)",
    {
        "<0 %": "{:.2f}%",
        ">1 %": "{:.2f}%",
        "Out %": "{:.2f}%",
        "Pred. min": "{:.6f}",
        "Pred. max": "{:.6f}",
    },
)
linear_plot = create_linear_out_of_range_plot(
    stage3.linear_diagnostics,
    PROJECT_ROOT / "artifacts" / "final_delivery" / "linear_out_of_range.png",
)
display(Image(filename=str(linear_plot), width=850))
"""
    )

    add_markdown(report_markdown.LOGISTIC)
    add_code(
        """coefficient_rows = []
for feature_set in ("full_features", "url_only_features"):
    subset = stage3.coefficients[
        stage3.coefficients["feature_set"] == feature_set
    ]
    coefficient_rows.append(
        subset.sort_values("coefficient", ascending=False).head(5)
    )
    coefficient_rows.append(subset.sort_values("coefficient").head(5))
coefficient_display = pd.concat(coefficient_rows).drop_duplicates(
    subset=["feature_set", "feature"]
)
coefficient_display = coefficient_display[[
    "feature_set", "feature", "coefficient", "abs_coefficient", "direction",
]].rename(columns={
    "feature_set": "Features",
    "feature": "Feature",
    "coefficient": "Coef.",
    "abs_coefficient": "|Coef.|",
    "direction": "Direction",
})
show_table(
    coefficient_display,
    "Table 14. Largest positive and negative logistic coefficients "
    "(Training Split Only, n = 24,000)",
    {"Coef.": "{:.4f}", "|Coef.|": "{:.4f}"},
)
show_artifact("artifacts/models/logistic_coefficients.png")
"""
    )

    add_markdown(report_markdown.SVM)
    add_code(
        """svm_metrics = stage3.comparison[
    stage3.comparison["model"] == "nonlinear_svm_rbf"
]
svm_runs = {
    run["feature_set"]: run
    for run in stage3.training_metadata["runs"]
    if run["model"] == "nonlinear_svm_rbf"
}
parameters = stage3.training_metadata["model_parameters"][
    "nonlinear_svm_rbf"
]
feature_labels = {
    "full_features": "Full",
    "url_only_features": "URL-only",
}
svm_rows = []
for row in svm_metrics.itertuples(index=False):
    details = svm_runs[row.feature_set]["details"]
    legitimate_sv, phishing_sv = details["support_vectors_per_class"]
    kernel_setup = "{} / {} / {}".format(
        parameters["kernel"], details["C"], details["gamma"]
    )
    svm_rows.append({
        "Features": feature_labels[row.feature_set],
        "Predictors": row.feature_count,
        "Kernel / C / Gamma": kernel_setup,
        "Total SVs": details["total_support_vectors"],
        "SVs (Legit / Phish)": "{} / {}".format(
            legitimate_sv, phishing_sv
        ),
        "Acc.": row.accuracy,
        "F1": row.f1,
        "AUC": row.roc_auc,
        "FP": row.fp,
        "FN": row.fn,
    })
assert len(svm_rows) == 2
show_table(
    pd.DataFrame(svm_rows),
    "Table 15. Nonlinear RBF SVM model summary and support-vector "
    "diagnostics (Test set n = 6,000)",
    {"Acc.": "{:.6f}", "F1": "{:.6f}", "AUC": "{:.7f}"},
)
"""
    )

    add_markdown(report_markdown.COMPARISON)
    add_code(
        """comparison_columns = [
    "feature_set", "model", "accuracy", "precision", "recall", "f1",
    "roc_auc", "tn", "fp", "fn", "tp",
]
model_display = stage3.comparison[comparison_columns].rename(columns={
    "feature_set": "Features",
    "model": "Model",
    "accuracy": "Acc.",
    "precision": "Prec.",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "AUC",
})
show_table(
    model_display,
    "Table 16. Supervised model comparison and confusion-matrix counts "
    "(Test set n = 6,000)",
    {
        "Acc.": "{:.6f}",
        "Prec.": "{:.6f}",
        "Recall": "{:.6f}",
        "F1": "{:.6f}",
        "AUC": "{:.7f}",
    },
)
tradeoffs = stage3.feature_set_comparison[
    stage3.feature_set_comparison["metric"].isin([
        "f1", "roc_auc", "fp", "fn",
    ])
]
tradeoffs = tradeoffs.rename(columns={
    "model": "Model",
    "metric": "Metric",
    "full_features": "Full",
    "url_only_features": "URL-only",
    "delta_full_minus_url_only": "Full-URL",
})
show_table(
    tradeoffs,
    "Table 17. Full-feature minus URL-only tradeoffs (Test set n = 6,000)",
    {"Full": "{:.7f}", "URL-only": "{:.7f}", "Full-URL": "{:.7f}"},
)
f1_plot = create_model_f1_plot(
    stage3.comparison,
    PROJECT_ROOT / "artifacts" / "final_delivery" / "model_f1_comparison.png",
)
display(Image(filename=str(f1_plot), width=850))
show_artifact("artifacts/evaluation/confusion_matrices.png")
show_artifact("artifacts/evaluation/roc_curves.png")
"""
    )

    add_markdown(report_markdown.TWO_STAGE)
    add_markdown(report_markdown.LIMITATIONS)
    add_markdown(report_markdown.CONCLUSION)
    add_markdown(report_markdown.REPRODUCIBILITY)
    add_code(
        """notebook_json = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
markdown_word_count = count_notebook_markdown_words(NOTEBOOK_PATH)
error_outputs = [
    output
    for cell in notebook_json["cells"]
    if cell.get("cell_type") == "code"
    for output in cell.get("outputs", [])
    if output.get("output_type") == "error"
]
stream_outputs = [
    output
    for cell in notebook_json["cells"]
    if cell.get("cell_type") == "code"
    for output in cell.get("outputs", [])
    if output.get("output_type") == "stream"
]
assert markdown_word_count > 1000, markdown_word_count
assert not error_outputs, error_outputs
assert not stream_outputs, stream_outputs
assert DATA_PATH.is_file()
assert source_overlap == 0
"""
    )

    for index, cell in enumerate(notebook["cells"]):
        if cell.cell_type != "code":
            continue
        compile(cell.source, "Notebook cell {}".format(index), "exec")
        for line_number, line in enumerate(cell.source.splitlines(), start=1):
            if len(line) > MAX_CODE_LINE_LENGTH:
                raise ValueError(
                    "Notebook cell {} line {} exceeds {} characters.".format(
                        index, line_number, MAX_CODE_LINE_LENGTH
                    )
                )
    output_path = root / NOTEBOOK_FILENAME
    nbf.write(notebook, str(output_path))
    return output_path
