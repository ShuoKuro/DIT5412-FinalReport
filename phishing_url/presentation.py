from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import pandas as pd

from .pptx_layout import (
    add_bullets,
    add_callout,
    add_image_contain,
    add_process_boxes,
    add_slide,
    add_table,
    add_text,
    new_presentation,
    validate_presentation,
)


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def build_presentation(project_root: Union[str, Path] = ".") -> tuple:
    root = Path(project_root).resolve()
    artifacts = root / "artifacts"
    final_assets = artifacts / "final_delivery"
    audit = _json(artifacts / "audit" / "audit_summary.json")
    config = _json(artifacts / "feature_config.json")
    eda = _json(artifacts / "eda" / "eda_summary.json")
    kmeans = _json(artifacts / "kmeans" / "kmeans_metadata.json")
    risk = pd.read_csv(artifacts / "kmeans" / "cluster_risk_rates.csv")
    comparison = pd.read_csv(artifacts / "evaluation" / "model_comparison.csv")
    linear = pd.read_csv(artifacts / "models" / "linear_prediction_diagnostics.csv")

    presentation = new_presentation()

    slide = add_slide(presentation, "Phishing URL Detection", 1)
    add_text(slide, "Integrated analytical report", 0.7, 1.35, 11.9, 0.6, size=28, bold=True)
    add_text(slide, "Full-dataset audit  •  EDA  •  K-means  •  Supervised classification", 0.7, 2.05, 11.9, 0.5, size=18)
    add_callout(slide, "235,795\nfull-audit records", 0.75, 3.05, 3.7, 1.25, size=22)
    add_callout(slide, "30,000\nstratified sample", 4.82, 3.05, 3.7, 1.25, size=22)
    add_callout(slide, "F1 = 0.999611\nURL-only RBF SVM\n2 FN / 0 FP", 8.89, 3.05, 3.7, 1.25, size=19)
    add_text(slide, "Course: DIT5412", 0.75, 4.65, 11.8, 0.35, size=16, bold=True)
    add_text(slide, "Group Members: Fok Ho Yin (250346236), Yeung Chun kit (250276567)\nChu Lok Hang (250511652), Au-Yeung Man Ching Rachel (250346168)", 0.75, 5.08, 11.8, 0.8, size=13)
    add_text(slide, "Frozen local evidence  |  Train-only preprocessing  |  Reproducible Notebook", 0.75, 6.25, 11.8, 0.5, size=15)

    slide = add_slide(presentation, "Research motivation and questions", 2)
    add_bullets(slide, [
        "Which URL and webpage measurements distinguish phishing from legitimate records?",
        "Can unsupervised clusters reveal useful risk profiles without label fitting?",
        "What performance is retained when only 22 strictly URL-related predictors are used?",
        "How should the workflow balance missed phishing against false alarms on legitimate sites?",
    ], 0.75, 1.3, 11.8, 3.2, size=20)
    add_callout(slide, "FN: phishing passes through  →  direct security exposure", 0.75, 4.85, 5.8, 1.0, size=17)
    add_callout(slide, "FP: legitimate site is blocked  →  friction and support cost", 6.8, 4.85, 5.8, 1.0, size=17)

    slide = add_slide(presentation, "Dataset audit and feature representations", 3)
    audit_table = pd.DataFrame([
        ["Full shape", "235,795 × 56"],
        ["Legitimate (raw=1) / Phishing (raw=0)", "134,850 / 100,945"],
        ["Missing cells", "0"],
        ["Exact duplicate rows", "0"],
        ["IQR extreme flags", "16 columns retained for analysis"],
    ], columns=["Audit measure", "Observed value"])
    add_table(slide, audit_table, 0.7, 1.25, 6.0, 3.5, font_size=14)
    add_callout(slide, "50 predictors\nfull_features", 7.15, 1.35, 5.35, 1.1, size=22)
    add_callout(slide, "22 predictors\nurl_only_features", 7.15, 2.75, 5.35, 1.1, size=22)
    add_bullets(slide, [
        "Raw FILENAME, URL, Domain, TLD and Title excluded; title-match scores are not URL-only.",
        "is_phishing = 1 means Phishing (raw label = 0); raw label = 1 means Legitimate.",
        "Existing labels only; no external retrieval or private data collection.",
    ], 0.75, 4.95, 11.7, 1.55, size=16)

    slide = add_slide(presentation, "Leakage-prevention pipeline", 4)
    add_process_boxes(slide, [
        "Frozen local\narchive",
        "Full audit +\nexact deduplication",
        "Stratified\n30,000 sample",
        "Frozen split\n24k train / 6k test",
    ], 0.65, 1.3, 12.0, 1.15, size=14)
    add_process_boxes(slide, [
        "Fit medians +\nscaler on train",
        "Transform test\nwithout fitting",
        "Train models +\npost-hoc profiling",
    ], 1.35, 3.15, 10.6, 1.15, size=15)
    add_bullets(slide, [
        "Raw-label strata preserve the frozen rows; model fitting uses is_phishing with seed 42.",
        "EDA ranking uses train only; K-means is_phishing is introduced after assignment.",
        "SHA-256 checks cover source data, train, test and split indices; frozen metrics are revalidated.",
    ], 0.8, 4.85, 11.7, 1.65, size=17)

    slide = add_slide(presentation, "Class distribution remains aligned", 5)
    add_image_contain(slide, final_assets / "class_distribution.png", 0.65, 1.15, 12.0, 4.8)
    add_callout(slide, "Train: 13,726 legitimate / 10,274 phishing", 0.75, 6.05, 5.8, 0.65, size=15)
    add_callout(slide, "Test: 3,431 legitimate / 2,569 phishing", 6.8, 6.05, 5.8, 0.65, size=15)

    slide = add_slide(presentation, "EDA: class effects and distributions", 6)
    add_image_contain(slide, artifacts / "eda" / "key_feature_distributions.png", 0.35, 1.1, 6.25, 5.35)
    add_image_contain(slide, artifacts / "eda" / "class_boxplots.png", 6.72, 1.1, 6.25, 5.35)
    add_text(slide, "Lower in Phishing: URLSimilarityIndex d = -3.1125  |  HasSocialNet -2.7489  |  HasCopyrightInfo -2.3392", 0.7, 6.55, 12.0, 0.35, size=15, bold=True)

    slide = add_slide(presentation, "EDA: correlated measurements require cautious interpretation", 7)
    add_image_contain(slide, artifacts / "eda" / "correlation_heatmap.png", 0.45, 1.05, 7.55, 5.85)
    pairs = eda["top_high_correlation_pairs"][:3]
    pair_text = [
        "{} + {}\nr = {:.4f}".format(pair["feature_1"], pair["feature_2"], pair["pearson_correlation"])
        for pair in pairs
    ]
    add_bullets(slide, [
        "13 pairs exceed |r| = 0.85.",
        *pair_text,
        "Shared URL construction drives redundancy; coefficients are not independent causal effects.",
    ], 8.25, 1.35, 4.55, 4.9, size=16)

    slide = add_slide(presentation, "K-means: Elbow and Silhouette", 8)
    add_image_contain(slide, artifacts / "kmeans" / "elbow.png", 0.45, 1.15, 6.15, 4.85)
    add_image_contain(slide, artifacts / "kmeans" / "silhouette.png", 6.75, 1.15, 6.15, 4.85)
    add_callout(slide, "Selected k = 3  |  Elbow k = 3  |  k = 2 and k = 3 have equal displayed Silhouette", 0.75, 6.1, 11.8, 0.65, size=16)

    slide = add_slide(presentation, "K-means: broad profiles and an extreme micro-cluster", 9)
    risk_display = risk[["cluster", "train_count", "train_phishing_rate", "test_count", "test_phishing_rate"]].copy()
    risk_display.columns = ["Cluster", "Train n", "Train phishing", "Test n", "Test phishing"]
    for column in ["Train phishing", "Test phishing"]:
        risk_display[column] = risk_display[column].map(lambda value: "{:.3f}%".format(value * 100))
    add_table(slide, risk_display, 0.7, 1.15, 11.95, 2.0, font_size=14)
    add_bullets(slide, [
        "Cluster 2: broad high-risk profile; 98.214% train and 98.337% test phishing.",
        "Cluster 0: broad low-risk profile; 0.740% train and 0.732% test phishing.",
    ], 0.75, 3.45, 6.0, 2.1, size=17)
    add_callout(slide, "Cluster 1: train n = 2, test n = 1\nMean 1,898 URL digits and 369 obfuscated characters\nObserved phishing = 100%, but n is too small for a stable risk label", 7.05, 3.45, 5.55, 2.1, size=16)
    add_text(slide, "Treat the micro-cluster as an anomaly-review queue, not a stable population or classifier output.", 0.75, 6.0, 11.8, 0.55, size=16, bold=True)

    slide = add_slide(presentation, "Linear Regression: strong baseline, invalid probability scale", 10)
    add_image_contain(slide, final_assets / "linear_out_of_range.png", 0.45, 1.15, 7.5, 4.85)
    linear_display = linear[["feature_set", "outside_0_1_count", "outside_0_1_percentage"]].copy()
    linear_display.columns = ["Features", "Out-of-range n", "Out-of-range %"]
    linear_display["Out-of-range %"] = linear_display["Out-of-range %"].map(lambda value: "{:.2f}%".format(value))
    add_table(slide, linear_display, 8.15, 1.45, 4.65, 1.55, font_size=13)
    add_bullets(slide, [
        "Full F1 = 0.998245; URL-only F1 = 0.992154.",
        "Full features reduce missed phishing (FN) from 40 to 9; FP = 0.",
        "Ordinary least squares is unbounded and does not model a Bernoulli probability scale.",
    ], 8.2, 3.35, 4.5, 2.8, size=16)

    slide = add_slide(presentation, "Logistic Regression: coefficient diagnostics", 11)
    add_image_contain(slide, artifacts / "models" / "logistic_coefficients.png", 0.45, 1.05, 12.4, 4.95)
    add_callout(slide, "URLSimilarityIndex: negative in both models\nFull -5.5024  |  URL-only -8.6773", 0.65, 6.0, 5.85, 0.75, size=15)
    add_callout(slide, "IsHTTPS is also negative: dataset association, NOT causal evidence of legitimacy or protection", 6.8, 6.0, 5.85, 0.75, size=15)

    slide = add_slide(presentation, "Supervised results on the same 6,000-row test set", 12)
    model_table = comparison[["feature_set", "model", "accuracy", "f1", "roc_auc", "fp", "fn"]].copy()
    model_table.columns = ["Features", "Model", "Accuracy", "F1", "ROC-AUC", "FP", "FN"]
    for column in ["Accuracy", "F1"]:
        model_table[column] = model_table[column].map(lambda value: "{:.6f}".format(value))
    model_table["ROC-AUC"] = model_table["ROC-AUC"].map(lambda value: "{:.6f}".format(value))
    model_table["Features"] = model_table["Features"].map({"full_features": "Full", "url_only_features": "URL-only"})
    model_table["Model"] = model_table["Model"].map({
        "linear_regression": "Linear",
        "logistic_regression": "Logistic",
        "nonlinear_svm_rbf": "RBF SVM",
    })
    add_table(slide, model_table, 0.45, 1.05, 12.45, 3.35, font_size=11)
    add_image_contain(slide, final_assets / "model_f1_comparison.png", 1.0, 4.45, 11.3, 2.35)

    slide = add_slide(presentation, "Confusion matrices: zero false positives on test", 13)
    add_image_contain(slide, artifacts / "evaluation" / "confusion_matrices.png", 0.65, 1.0, 12.0, 5.55)
    add_callout(slide, "All six models: FP = 0 and TN = 3,431  |  FN ranges from 2 to 40 among 2,569 Phishing records", 0.75, 6.45, 11.8, 0.5, size=15)

    slide = add_slide(presentation, "ROC performance and representation tradeoffs", 14)
    add_image_contain(slide, artifacts / "evaluation" / "roc_curves.png", 0.35, 1.15, 8.1, 5.45)
    add_bullets(slide, [
        "URL-only RBF SVM: F1 0.999611, ROC-AUC 1.0, 2 FN / 0 FP.",
        "Full features help Linear most: 31 fewer FN.",
        "Full Logistic has 3 FN versus 4 with URL-only.",
        "SVM uses decision scores, not calibrated probabilities.",
        "Small error counts mean a few cases can change rankings.",
    ], 8.65, 1.35, 4.2, 4.8, size=16)

    slide = add_slide(presentation, "Recommended two-stage screening workflow", 15)
    add_process_boxes(slide, [
        "22 URL\npredictors",
        "Stage 1\nlightweight model",
        "Score + uncertainty\n+ error-cost policy",
    ], 0.7, 1.25, 11.95, 1.15, size=15)
    add_process_boxes(slide, [
        "Confident cases\napproved action",
        "Ambiguous / high-FN-cost\n50-feature second stage",
        "Extreme profiles\nmanual anomaly review",
    ], 0.7, 3.05, 11.95, 1.15, size=14)
    add_callout(slide, "Tune uncertainty bands and thresholds ONLY by cross-validation within the 24,000 training rows — never on test", 0.75, 4.7, 11.8, 0.8, size=16)
    add_bullets(slide, [
        "FN may expose users to credential theft; FP creates friction and support cost.",
        "Log predictions and drift; revalidate before deployment and after material changes.",
    ], 0.8, 5.75, 11.7, 1.05, size=16)

    slide = add_slide(presentation, "Limitations and final recommendation", 16)
    add_text(slide, "Limitations", 0.75, 1.2, 5.8, 0.45, size=22, bold=True)
    add_bullets(slide, [
        "Static sampling and label bias.",
        "Possible near-duplicates and related infrastructures across random splits.",
        "Temporal drift in attacker and legitimate-site behavior.",
        "No temporal, domain-grouped, external or prospective validation.",
        "SVM scores are uncalibrated; associations are non-causal.",
    ], 0.75, 1.8, 5.85, 3.8, size=16)
    add_text(slide, "Recommendation", 6.85, 1.2, 5.75, 0.45, size=22, bold=True)
    add_bullets(slide, [
        "Lead with URL-only RBF SVM on current evidence.",
        "Retain full features for targeted second-stage review.",
        "Select thresholds by train-internal validation only.",
        "Monitor drift, FP/FN costs and calibration; maintain rollback procedures.",
    ], 6.85, 1.8, 5.75, 3.4, size=16)
    add_callout(slide, "Reproducible evidence is strong — deployment still requires independent validation", 0.75, 5.85, 11.8, 0.8, size=18)

    validate_presentation(presentation)
    output_path = root / "Presentation.pptx"
    presentation.save(output_path)
    return output_path, len(presentation.slides)
