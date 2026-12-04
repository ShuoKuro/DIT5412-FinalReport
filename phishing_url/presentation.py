from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import pandas as pd

from .pptx_layout import (
    BLUE,
    DARK_LABEL,
    LIGHT,
    NAVY,
    RED,
    SKY,
    WARNING_FILL,
    WHITE,
    add_banner,
    add_bullets,
    add_cover_slide,
    add_image_contain,
    add_info_card,
    add_kpi_card,
    add_process_boxes,
    add_slide,
    add_table,
    add_text,
    new_presentation,
    validate_presentation,
)

MODEL_NAMES = {
    "linear_regression": "Linear",
    "logistic_regression": "Logistic",
    "nonlinear_svm_rbf": "RBF SVM",
}
FEATURE_NAMES = {
    "full_features": "Full",
    "url_only_features": "URL-only",
}


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _model_row(
    comparison: pd.DataFrame,
    feature_set: str,
    model: str,
) -> pd.Series:
    selected = comparison[
        (comparison["feature_set"] == feature_set)
        & (comparison["model"] == model)
    ]
    if len(selected) != 1:
        raise ValueError("Expected exactly one model row.")
    return selected.iloc[0]


def _svm_rows(comparison: pd.DataFrame, training: dict) -> pd.DataFrame:
    runs = {
        run["feature_set"]: run
        for run in training["runs"]
        if run["model"] == "nonlinear_svm_rbf"
    }
    rows = []
    for feature_set in ("full_features", "url_only_features"):
        metrics = _model_row(comparison, feature_set, "nonlinear_svm_rbf")
        details = runs[feature_set]["details"]
        rows.append(
            {
                "Feature set": (
                    "Full (50 features)"
                    if feature_set == "full_features"
                    else "URL-only (22 features)"
                ),
                "Support Vectors": details["total_support_vectors"],
                "Accuracy": "{:.6f}".format(metrics["accuracy"]),
                "F1": "{:.6f}".format(metrics["f1"]),
                "ROC-AUC": "{:.6f}".format(metrics["roc_auc"]),
                "FP": int(metrics["fp"]),
                "FN": int(metrics["fn"]),
            }
        )
    return pd.DataFrame(rows)


def build_presentation(project_root: Union[str, Path] = ".") -> tuple:
    root = Path(project_root).resolve()
    artifacts = root / "artifacts"
    final_assets = artifacts / "final_delivery"
    audit = _json(artifacts / "audit" / "audit_summary.json")
    config = _json(artifacts / "feature_config.json")
    eda = _json(artifacts / "eda" / "eda_summary.json")
    kmeans = _json(artifacts / "kmeans" / "kmeans_metadata.json")
    training = _json(artifacts / "models" / "model_training_metadata.json")
    split = _json(root / "processed" / "split_metadata.json")
    risk = pd.read_csv(artifacts / "kmeans" / "cluster_risk_rates.csv")
    cluster_means = pd.read_csv(artifacts / "kmeans" / "cluster_feature_means.csv")
    k_metrics = pd.read_csv(artifacts / "kmeans" / "k_metrics.csv")
    comparison = pd.read_csv(artifacts / "evaluation" / "model_comparison.csv")
    linear = pd.read_csv(artifacts / "models" / "linear_prediction_diagnostics.csv")
    coefficients = pd.read_csv(artifacts / "models" / "logistic_coefficients.csv")

    full_features = len(config["full_features"])
    url_features = len(config["url_only_features"])
    url_svm = _model_row(comparison, "url_only_features", "nonlinear_svm_rbf")
    full_svm = _model_row(comparison, "full_features", "nonlinear_svm_rbf")
    full_linear = _model_row(comparison, "full_features", "linear_regression")
    url_linear = _model_row(comparison, "url_only_features", "linear_regression")
    full_logistic = _model_row(
        comparison, "full_features", "logistic_regression"
    )
    url_logistic = _model_row(
        comparison, "url_only_features", "logistic_regression"
    )

    presentation = new_presentation()

    slide = add_cover_slide(presentation)
    add_text(
        slide,
        "Phishing URL Detection",
        0.75,
        0.70,
        11.85,
        0.62,
        size=36,
        color=WHITE,
        bold=True,
    )
    add_text(
        slide,
        "Auditing, Clustering, and Supervised Classification on UCI PhiUSIIL",
        0.75,
        1.48,
        11.85,
        0.67,
        size=20,
        color=SKY,
    )
    add_kpi_card(
        slide,
        "{:,}".format(audit["shape"]["rows"]),
        "Full-audit records",
        0.75,
        2.55,
        3.65,
        1.35,
        dark_bg=True,
    )
    add_kpi_card(
        slide,
        "{} vs. {}".format(url_features, full_features),
        "URL-only vs. full features",
        4.85,
        2.55,
        3.65,
        1.35,
        dark_bg=True,
    )
    add_kpi_card(
        slide,
        "{:.6f}".format(url_svm["f1"]),
        "Best F1 — URL-only RBF SVM",
        8.95,
        2.55,
        3.65,
        1.35,
        dark_bg=True,
    )
    add_text(
        slide,
        "Course: DIT5412 — Data Science",
        0.75,
        4.45,
        11.85,
        0.35,
        size=16,
        color=WHITE,
        bold=True,
    )
    add_text(
        slide,
        "Date: December 6, 2026",
        0.75,
        4.90,
        11.85,
        0.35,
        size=16,
        color=DARK_LABEL,
    )
    add_text(
        slide,
        "Group Members: Fok Ho Yin (250346236)  •  "
        "Yeung Chun kit (250276567)",
        0.75,
        5.42,
        11.85,
        0.35,
        size=15,
        color=WHITE,
    )
    add_text(
        slide,
        "Chu Lok Hang (250511652)  •  "
        "Au-Yeung Man Ching Rachel (250346168)",
        0.75,
        5.86,
        11.85,
        0.35,
        size=15,
        color=DARK_LABEL,
    )
    add_text(
        slide,
        "Frozen local evidence  •  Train-only preprocessing  •  Reproducible analysis",
        0.75,
        6.62,
        11.85,
        0.30,
        size=13,
        color=SKY,
    )

    slide = add_slide(presentation, "Goal and Research Motivation", 2)
    add_banner(
        slide,
        "Goal: Detect phishing URLs accurately with minimal webpage fetching.",
        0.55,
        1.02,
        12.23,
        0.66,
        fill=BLUE,
        size=16,
    )
    add_bullets(
        slide,
        [
            "Which URL and webpage signals best separate phishing from "
            "legitimate sites?",
            "Can K-means reveal useful risk groups without using labels?",
            "How much accuracy can we keep with only 22 URL-level features?",
            "How should we balance missed attacks against blocked legitimate sites?",
        ],
        0.75,
        1.95,
        11.85,
        2.55,
        size=17,
    )
    add_info_card(
        slide,
        "False Negative (FN)",
        ["Phishing slips through → direct user security risk"],
        0.55,
        4.90,
        5.99,
        1.45,
        accent=RED,
        fill=WARNING_FILL,
        heading_size=16,
        body_size=14,
    )
    add_info_card(
        slide,
        "False Positive (FP)",
        ["Legitimate site blocked → user friction & support cost"],
        6.79,
        4.90,
        5.99,
        1.45,
        accent=BLUE,
        heading_size=16,
        body_size=14,
    )

    slide = add_slide(presentation, "Data Source and Dataset Audit", 3)
    add_banner(
        slide,
        "Data Source: UCI Machine Learning Repository — PhiUSIIL Phishing URL "
        "Dataset (archive.ics.uci.edu/dataset/967; Prasad & Chandra, 2023)",
        0.55,
        1.02,
        12.23,
        0.75,
        size=14,
    )
    label_counts = {
        row["class_name"]: row["count"] for row in audit["label_distribution"]
    }
    audit_table = pd.DataFrame(
        [
            [
                "Full dataset shape",
                "{:,} × {}".format(
                    audit["shape"]["rows"], audit["shape"]["columns"]
                ),
            ],
            [
                "Legitimate / Phishing",
                "{:,} / {:,}".format(
                    label_counts["Legitimate"], label_counts["Phishing"]
                ),
            ],
            ["Missing cells", str(audit["total_missing_cells"])],
            ["Exact duplicate rows", str(audit["fully_duplicate_rows"])],
            [
                "IQR extreme flags",
                "{} columns retained".format(
                    len(
                        audit["numeric_anomaly_screening"][
                            "columns_with_iqr_extremes"
                        ]
                    )
                ),
            ],
        ],
        columns=["Audit measure", "Observed value"],
    )
    add_table(
        slide,
        audit_table,
        0.55,
        2.02,
        6.25,
        2.65,
        font_size=13,
        left_cols={0},
    )
    add_kpi_card(
        slide,
        str(full_features),
        "full_features (URL + webpage)",
        7.20,
        2.02,
        5.58,
        1.12,
        value_size=26,
    )
    add_kpi_card(
        slide,
        str(url_features),
        "url_only_features (strictly URL-level)",
        7.20,
        3.43,
        5.58,
        1.12,
        value_size=26,
    )
    add_bullets(
        slide,
        [
            "Raw strings are excluded; webpage title-match scores are not URL-only.",
            "is_phishing = 1 means Phishing (raw label = 0).",
            "Use the frozen local dataset only; no live scraping or new labels.",
        ],
        0.75,
        4.95,
        11.85,
        1.55,
        size=15,
    )

    slide = add_slide(presentation, "Leakage-Prevention Pipeline", 4)
    add_process_boxes(
        slide,
        [
            "Frozen local archive",
            "Full audit + exact deduplication",
            "Stratified 30,000-row sample",
            "Frozen split: 24k train / 6k test",
        ],
        0.55,
        1.20,
        12.23,
        1.05,
        size=14,
    )
    add_process_boxes(
        slide,
        [
            "Fit medians + scaler on train",
            "Transform test without fitting",
            "Train models + post-hoc profiling",
        ],
        1.25,
        3.05,
        10.83,
        1.05,
        size=14.5,
    )
    add_bullets(
        slide,
        [
            "Seed 42 freezes the 24,000-row train / 6,000-row test split.",
            "Imputers, scalers, EDA rankings, and K-means are fitted on train only.",
            "SHA-256 hashes verify the source data, split indices, and frozen results.",
        ],
        0.75,
        4.85,
        11.85,
        1.60,
        size=15.5,
    )

    slide = add_slide(presentation, "Algorithms Used and Analytical Roles", 5)
    algorithm_table = pd.DataFrame(
        [
            [
                "K-means Clustering",
                "Unsupervised",
                "k = 2..8; selected k = 3; 50 scaled features; no labels",
                "Find broad risk groups and extreme URL anomalies",
            ],
            [
                "Linear Regression",
                "Supervised baseline",
                "OLS; threshold = 0.5; 50 and 22 features",
                "Test linear signal and expose invalid probability scores",
            ],
            [
                "Logistic Regression",
                "Supervised linear",
                "L2; lbfgs; C = 1.0; 50 and 22 features",
                "Give bounded probabilities and coefficient diagnostics",
            ],
            [
                "Nonlinear SVM (RBF)",
                "Supervised nonlinear",
                'RBF; C = 1.0; gamma = "scale"; 50 and 22 features',
                "Capture nonlinear patterns and compare feature sets",
            ],
        ],
        columns=["Algorithm", "Type", "Key Setup", "Analytical Role"],
    )
    add_table(
        slide,
        algorithm_table,
        0.55,
        1.12,
        12.23,
        4.75,
        font_size=13,
        left_cols={0, 1, 2, 3},
    )
    add_banner(
        slide,
        "Together, all four algorithms link feature patterns, anomalies, and "
        "classification into one workflow.",
        0.55,
        6.08,
        12.23,
        0.62,
        fill=BLUE,
    )

    slide = add_slide(presentation, "Class Balance Across Splits", 6)
    add_image_contain(
        slide, final_assets / "class_distribution.png", 0.77, 1.05, 11.8, 4.65
    )
    train_distribution = split["label_distribution"]["train"]
    test_distribution = split["label_distribution"]["test"]
    add_kpi_card(
        slide,
        "{:,} / {:,}".format(
            train_distribution["0"]["count"], train_distribution["1"]["count"]
        ),
        "Train: Legitimate / Phishing ({:,} rows)".format(split["train_rows"]),
        0.55,
        5.83,
        5.99,
        0.95,
        value_size=22,
        label_size=12.5,
    )
    add_kpi_card(
        slide,
        "{:,} / {:,}".format(
            test_distribution["0"]["count"], test_distribution["1"]["count"]
        ),
        "Test: Legitimate / Phishing ({:,} rows)".format(split["test_rows"]),
        6.79,
        5.83,
        5.99,
        0.95,
        value_size=22,
        label_size=12.5,
    )

    slide = add_slide(presentation, "EDA: Key Feature Distributions", 7)
    add_image_contain(
        slide,
        artifacts / "eda" / "key_feature_distributions.png",
        0.55,
        1.05,
        12.2,
        5.05,
    )
    effects = eda["top_train_class_effects"][:3]
    effect_text = "  |  ".join(
        "{} (d = {:.2f})".format(effect["feature"], effect["cohens_d"])
        for effect in effects
    )
    add_banner(
        slide,
        "Train-only effect sizes (lower in Phishing): " + effect_text,
        0.55,
        6.22,
        12.23,
        0.62,
        size=14.5,
    )

    slide = add_slide(presentation, "EDA: Class-Grouped Boxplots", 8)
    add_image_contain(
        slide, artifacts / "eda" / "class_boxplots.png", 0.55, 1.05, 12.2, 5.05
    )
    add_banner(
        slide,
        "Legitimate records cluster at URLSimilarityIndex = 100 and IsHTTPS = 1; "
        "phishing shows wide spread and missing trust cues.",
        0.55,
        6.22,
        12.23,
        0.62,
        size=14.5,
    )

    slide = add_slide(presentation, "EDA: Feature Correlation & Multicollinearity", 9)
    add_image_contain(
        slide,
        artifacts / "eda" / "correlation_heatmap.png",
        0.55,
        1.05,
        7.4,
        5.65,
    )
    add_kpi_card(
        slide,
        str(eda["high_correlation_pair_count"]),
        "Feature pairs with |r| >= 0.85",
        8.15,
        1.05,
        4.63,
        1.05,
        value_size=25,
        label_size=12.5,
    )
    short_names = {
        "DomainTitleMatchScore": "DomainTitleMatch",
        "URLTitleMatchScore": "URLTitleMatch",
        "NoOfObfuscatedChar": "ObfuscatedChar",
        "NoOfAmpersandInURL": "Ampersand",
        "NoOfLettersInURL": "LettersInURL",
    }
    pairs = eda["top_high_correlation_pairs"][:3]
    pair_table = pd.DataFrame(
        [
            [
                "{} + {}".format(
                    short_names.get(pair["feature_1"], pair["feature_1"]),
                    short_names.get(pair["feature_2"], pair["feature_2"]),
                ),
                "{:.3f}".format(pair["pearson_correlation"]),
            ]
            for pair in pairs
        ],
        columns=["Correlated pair", "r"],
    )
    add_table(
        slide,
        pair_table,
        8.15,
        2.35,
        4.63,
        1.75,
        font_size=12.5,
        left_cols={0, 1},
    )
    add_info_card(
        slide,
        "Caution: redundant signals",
        [
            "Shared URL/title strings cause redundancy.",
            "Coefficients are not causal proof.",
        ],
        8.15,
        4.40,
        4.63,
        1.70,
        accent=RED,
        fill=WARNING_FILL,
        body_size=12.5,
    )

    slide = add_slide(presentation, "K-means: Choosing k via Elbow & Silhouette", 10)
    add_image_contain(
        slide, artifacts / "kmeans" / "elbow.png", 0.55, 1.08, 6.05, 4.75
    )
    add_image_contain(
        slide, artifacts / "kmeans" / "silhouette.png", 6.73, 1.08, 6.05, 4.75
    )
    selection = kmeans["selection"]
    selected_metrics = k_metrics.loc[
        k_metrics["k"] == selection["selected_k"]
    ].iloc[0]
    silhouette = k_metrics.loc[k_metrics["k"] == 2, "silhouette"].iloc[0]
    add_banner(
        slide,
        "Selected k = {}  |  Elbow = {} ({:.2f}% SSE drop)  |  "
        "k = 2 & k = 3 tie on sampled Silhouette ({:.4f})".format(
            selection["selected_k"],
            selection["elbow_k"],
            selected_metrics["inertia_reduction_pct"],
            silhouette,
        ),
        0.55,
        6.05,
        12.23,
        0.72,
        size=14.5,
    )

    slide = add_slide(
        presentation, "K-means: Broad Risk Profiles & Outlier Micro-cluster", 11
    )
    risk_display = risk[[
        "cluster",
        "train_count",
        "train_phishing_rate",
        "test_count",
        "test_phishing_rate",
    ]].copy()
    risk_display.columns = [
        "Cluster",
        "Train n",
        "Train phishing",
        "Test n",
        "Test phishing",
    ]
    for column in ["Train phishing", "Test phishing"]:
        risk_display[column] = risk_display[column].map(
            lambda value: "{:.2f}%".format(value * 100)
        )
    add_table(
        slide,
        risk_display,
        0.55,
        1.08,
        12.23,
        1.75,
        font_size=13.5,
        highlight_rows={3},
    )
    high_risk = risk.loc[risk["cluster"] == 2].iloc[0]
    low_risk = risk.loc[risk["cluster"] == 0].iloc[0]
    micro = risk.loc[risk["cluster"] == 1].iloc[0]
    micro_means = cluster_means.loc[cluster_means["cluster"] == 1].iloc[0]
    add_info_card(
        slide,
        "Broad Risk Profiles",
        [
            "Cluster 2: High risk — {:.2f}% train / {:.2f}% test phishing".format(
                high_risk["train_phishing_rate"] * 100,
                high_risk["test_phishing_rate"] * 100,
            ),
            "Cluster 0: Low risk — {:.2f}% train / {:.2f}% test phishing".format(
                low_risk["train_phishing_rate"] * 100,
                low_risk["test_phishing_rate"] * 100,
            ),
            "These broad groups are large enough for useful comparisons.",
        ],
        0.55,
        3.15,
        5.99,
        2.95,
        heading_size=16,
        body_size=14,
    )
    add_info_card(
        slide,
        "Cluster 1: Extreme Micro-cluster (n = {} train, {} test)".format(
            int(micro["train_count"]), int(micro["test_count"])
        ),
        [
            "Mean {:,.0f} URL digits & {:,.0f} obfuscated chars.".format(
                micro_means["NoOfDegitsInURL"],
                micro_means["NoOfObfuscatedChar"],
            ),
            "100% phishing observed, but n is too small.",
            "Treat it as an anomaly-review queue, not a stable risk group.",
        ],
        6.79,
        3.15,
        5.99,
        2.95,
        accent=RED,
        fill=WARNING_FILL,
        heading_size=15,
        body_size=14,
    )

    slide = add_slide(
        presentation, "Linear Regression: Baseline & Probability Limits", 12
    )
    add_image_contain(
        slide, final_assets / "linear_out_of_range.png", 0.55, 1.10, 7.2, 4.9
    )
    linear_display = linear[[
        "feature_set",
        "outside_0_1_count",
        "outside_0_1_percentage",
    ]].copy()
    linear_display.columns = ["Features", "Out-of-range n", "Out-of-range %"]
    linear_display["Features"] = linear_display["Features"].map(FEATURE_NAMES)
    linear_display["Out-of-range %"] = linear_display["Out-of-range %"].map(
        lambda value: "{:.2f}%".format(value)
    )
    add_table(
        slide,
        linear_display,
        8.05,
        1.20,
        4.73,
        1.50,
        font_size=13,
        left_cols={0},
    )
    add_bullets(
        slide,
        [
            "Full F1 = {:.6f} vs. URL-only {:.6f}.".format(
                full_linear["f1"], url_linear["f1"]
            ),
            "Full cuts FN from {} to {}.".format(
                int(url_linear["fn"]), int(full_linear["fn"])
            ),
            "OLS outputs fall outside [0, 1] and are not valid probabilities.",
        ],
        8.05,
        3.05,
        4.60,
        3.05,
        size=15.5,
    )

    slide = add_slide(presentation, "Logistic Regression: Coefficient Diagnostics", 13)
    add_image_contain(
        slide,
        artifacts / "models" / "logistic_coefficients.png",
        0.55,
        1.05,
        12.2,
        4.65,
    )
    indexed_coefficients = coefficients.set_index(["feature_set", "feature"])[
        "coefficient"
    ]
    add_info_card(
        slide,
        "Strongest Negative Predictor",
        [
            "URLSimilarityIndex ({:.2f} Full | {:.2f} URL-only)".format(
                indexed_coefficients.loc[("full_features", "URLSimilarityIndex")],
                indexed_coefficients.loc[("url_only_features", "URLSimilarityIndex")],
            ),
            "Strongly lowers phishing log-odds.",
        ],
        0.55,
        5.75,
        5.99,
        1.13,
        accent=BLUE,
        heading_size=14.5,
        body_size=13.5,
    )
    add_info_card(
        slide,
        "Non-Causal Caveat (IsHTTPS)",
        [
            "IsHTTPS ({:.2f} Full | {:.2f} URL-only)".format(
                indexed_coefficients.loc[("full_features", "IsHTTPS")],
                indexed_coefficients.loc[("url_only_features", "IsHTTPS")],
            ),
            "Dataset bias, NOT proof that HTTPS prevents phishing.",
        ],
        6.79,
        5.75,
        5.99,
        1.13,
        accent=RED,
        fill=WARNING_FILL,
        heading_size=14.5,
        body_size=13.5,
    )

    slide = add_slide(presentation, "Nonlinear RBF SVM: Key Findings", 14)
    svm_display = _svm_rows(comparison, training)
    add_table(
        slide,
        svm_display,
        0.55,
        1.05,
        12.23,
        1.55,
        font_size=13,
        left_cols={0},
        highlight_rows={2},
    )
    svm_runs = {
        run["feature_set"]: run["details"]
        for run in training["runs"]
        if run["model"] == "nonlinear_svm_rbf"
    }
    full_sv = svm_runs["full_features"]["total_support_vectors"]
    url_sv = svm_runs["url_only_features"]["total_support_vectors"]
    sv_reduction = (full_sv - url_sv) / full_sv * 100
    add_kpi_card(
        slide,
        "{:.1f}%".format(sv_reduction),
        "Fewer support vectors ({} vs. {})".format(url_sv, full_sv),
        0.55,
        2.95,
        3.87,
        1.25,
        value_size=26,
        label_size=12.5,
    )
    add_kpi_card(
        slide,
        "{} vs. {}".format(int(url_svm["fn"]), int(full_svm["fn"])),
        "Half the false negatives (URL-only vs. Full)",
        4.73,
        2.95,
        3.87,
        1.25,
        value_size=26,
        label_size=12.5,
    )
    add_kpi_card(
        slide,
        "0 FP",
        "Zero false positives on test",
        8.91,
        2.95,
        3.87,
        1.25,
        accent=NAVY,
        value_size=26,
        label_size=12.5,
    )
    add_bullets(
        slide,
        [
            "Strongest Stage-1 candidate with only 22 URL features.",
            "Uses uncalibrated decision scores, not probabilities.",
            "Near-ceiling scores still need drift monitoring and external tests.",
        ],
        0.75,
        4.65,
        11.85,
        1.65,
        size=15,
    )

    slide = add_slide(presentation, "Overall Model Comparison — 6,000 Test Rows", 15)
    model_table = comparison[[
        "feature_set",
        "model",
        "accuracy",
        "f1",
        "roc_auc",
        "fp",
        "fn",
    ]].copy()
    model_table.columns = ["Features", "Model", "Accuracy", "F1", "ROC-AUC", "FP", "FN"]
    for column in ["Accuracy", "F1", "ROC-AUC"]:
        model_table[column] = model_table[column].map(
            lambda value: "{:.6f}".format(value)
        )
    model_table["Features"] = model_table["Features"].map(FEATURE_NAMES)
    model_table["Model"] = model_table["Model"].map(MODEL_NAMES)
    winning_row = int(
        model_table.index[
            (model_table["Features"] == "URL-only")
            & (model_table["Model"] == "RBF SVM")
        ][0]
    ) + 1
    add_table(
        slide,
        model_table,
        0.55,
        1.02,
        12.23,
        2.55,
        font_size=12.5,
        left_cols={0, 1},
        highlight_rows={winning_row},
    )
    add_image_contain(
        slide, final_assets / "model_f1_comparison.png", 0.55, 3.78, 12.23, 3.05
    )

    slide = add_slide(presentation, "Confusion Matrices: Zero False Positives", 16)
    add_image_contain(
        slide,
        artifacts / "evaluation" / "confusion_matrices.png",
        0.77,
        1.00,
        11.8,
        5.20,
    )
    add_banner(
        slide,
        "All 6 models achieve FP = 0 and TN = {:,}  |  Missed phishing (FN) "
        "ranges from {} to {} out of {:,}".format(
            int(comparison["tn"].iloc[0]),
            int(comparison["fn"].min()),
            int(comparison["fn"].max()),
            test_distribution["1"]["count"],
        ),
        0.55,
        6.33,
        12.23,
        0.52,
        size=14.5,
    )

    slide = add_slide(presentation, "ROC Curves & Feature-Set Tradeoffs", 17)
    add_image_contain(
        slide, artifacts / "evaluation" / "roc_curves.png", 0.55, 1.05, 8.0, 5.3
    )
    add_info_card(
        slide,
        "Feature-Set Tradeoffs",
        [
            "• URL-only RBF SVM leads: F1 {:.6f}, {} FN.".format(
                url_svm["f1"], int(url_svm["fn"])
            ),
            "• Full features help Linear most ({} FN).".format(
                int(full_linear["fn"] - url_linear["fn"])
            ),
            "• Logistic differs by only 1 FN ({} vs. {}).".format(
                int(full_logistic["fn"]), int(url_logistic["fn"])
            ),
            "• Tiny error differences mean rankings need external testing.",
        ],
        8.80,
        1.20,
        3.98,
        4.95,
        heading_size=15.5,
        body_size=14.5,
    )

    slide = add_slide(
        presentation, "Connecting All Four Algorithms: Two-Stage Workflow", 18
    )
    add_info_card(
        slide,
        "EDA + Logistic",
        ["Top URL & trust signals align across effects and coefficients."],
        0.55,
        1.05,
        3.85,
        1.45,
        heading_size=14.5,
        body_size=12.5,
    )
    add_info_card(
        slide,
        "Linear Baseline",
        ["Proves linear signal, but out-of-range scores require Logistic/SVM."],
        4.74,
        1.05,
        3.85,
        1.45,
        heading_size=14.5,
        body_size=12.5,
    )
    add_info_card(
        slide,
        "K-means Outliers",
        ["Extreme URL counts justify a manual anomaly-review queue."],
        8.93,
        1.05,
        3.85,
        1.45,
        accent=RED,
        fill=WARNING_FILL,
        heading_size=14.5,
        body_size=12.5,
    )
    add_process_boxes(
        slide,
        [
            "Stage 1: 22-Feature RBF SVM\nFast URL-only screen",
            "Uncertainty & FN/FP Cost Gate\nTrain-only thresholds",
            "Stage 2: 50-Feature / Manual Review\nUncertain or extreme cases",
        ],
        0.55,
        3.20,
        12.23,
        1.30,
        size=13.5,
    )
    add_banner(
        slide,
        "Rule: Tune thresholds and uncertainty bands ONLY via cross-validation "
        "inside the 24,000 train rows — never on test.",
        0.55,
        5.70,
        12.23,
        0.85,
        fill=RED,
        size=14.5,
    )

    slide = add_slide(presentation, "Limitations & Actionable Next Steps", 19)
    add_info_card(
        slide,
        "Key Limitations",
        [
            "• Static dataset; URLSimilarityIndex and HTTPS reflect collection bias.",
            "• Near-duplicate domains may cross the random train/test split.",
            "• Attackers and legitimate sites change over time.",
            "• SVM scores are uncalibrated; coefficients are not causal.",
        ],
        0.55,
        1.10,
        5.99,
        4.75,
        accent=RED,
        fill=WARNING_FILL,
        heading_size=17,
        body_size=14.5,
    )
    add_info_card(
        slide,
        "Actionable Recommendations",
        [
            "• Deploy the 22-feature RBF SVM as a Stage-1 screen.",
            "• Reserve the 50-feature model + manual review for hard cases.",
            "• Set cost-aware thresholds with train cross-validation only.",
            "• Run temporal and external validation before live launch.",
        ],
        6.79,
        1.10,
        5.99,
        4.75,
        accent=BLUE,
        fill=LIGHT,
        heading_size=17,
        body_size=14.5,
    )
    add_banner(
        slide,
        "Strong reproducible baseline — ready for external and temporal "
        "validation before deployment.",
        0.55,
        6.12,
        12.23,
        0.68,
        size=16,
    )

    validate_presentation(presentation)
    output_path = root / "Presentation.pptx"
    presentation.save(output_path)
    return output_path, len(presentation.slides)
