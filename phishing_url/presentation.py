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

    slide = add_slide(presentation, "Phishing URL Detection", 1)
    add_text(
        slide, "Integrated analytical report", 0.7, 1.2, 11.9, 0.5,
        size=27, bold=True,
    )
    add_text(
        slide,
        "Full-dataset audit  •  EDA  •  K-means  •  Supervised classification",
        0.7, 1.82, 11.9, 0.45, size=17,
    )
    add_callout(
        slide, "235,795\nfull-audit records", 0.75, 2.55, 3.7, 1.15, size=21
    )
    add_callout(
        slide, "30,000\nstratified sample", 4.82, 2.55, 3.7, 1.15, size=21
    )
    add_callout(
        slide,
        "F1 = {:.6f}\nURL-only RBF SVM\n{} FN / {} FP".format(
            url_svm["f1"], int(url_svm["fn"]), int(url_svm["fp"])
        ),
        8.89, 2.55, 3.7, 1.15, size=18,
    )
    add_text(
        slide, "Course: DIT5412 — Data Science", 0.75, 4.05, 11.8, 0.35,
        size=16, bold=True,
    )
    add_text(slide, "Date: December 6, 2026", 0.75, 4.47, 11.8, 0.35, size=16)
    add_text(
        slide,
        "Group Members: Fok Ho Yin (250346236), "
        "Yeung Chun kit (250276567)\n"
        "Chu Lok Hang (250511652), "
        "Au-Yeung Man Ching Rachel (250346168)",
        0.75, 5.0, 11.8, 0.8, size=13,
    )
    add_text(
        slide,
        "Frozen local evidence  |  Train-only preprocessing  |  "
        "Reproducible Notebook",
        0.75, 6.2, 11.8, 0.45, size=14,
    )

    slide = add_slide(presentation, "Goal and research motivation", 2)
    add_text(
        slide,
        "Goal: detect phishing URLs accurately while minimizing missed attacks "
        "and unnecessary blocks.",
        0.75, 1.1, 11.8, 0.65, size=19, bold=True,
    )
    add_text(
        slide,
        "Motivation: a lightweight URL-based screen could reserve costly "
        "webpage analysis for uncertain cases.",
        0.75, 1.82, 11.8, 0.55, size=17,
    )
    add_bullets(
        slide,
        [
            "Which URL and webpage measurements distinguish phishing from "
            "legitimate records?",
            "Can unsupervised clusters reveal useful risk profiles without "
            "label fitting?",
            "What performance is retained with only 22 strictly URL-related "
            "predictors?",
            "How should the workflow balance missed phishing against false "
            "alarms on legitimate sites?",
        ],
        0.75, 2.55, 11.8, 2.55, size=17,
    )
    add_callout(
        slide,
        "FN: phishing passes through  →  direct security exposure",
        0.75, 5.45, 5.8, 0.9, size=16,
    )
    add_callout(
        slide,
        "FP: legitimate site is blocked  →  friction and support cost",
        6.8, 5.45, 5.8, 0.9, size=16,
    )

    slide = add_slide(presentation, "Data source and dataset audit", 3)
    add_text(
        slide,
        "Data Source: UCI Machine Learning Repository — PhiUSIIL Phishing URL "
        "Dataset (archive.ics.uci.edu/dataset/967; Prasad & Chandra, 2023)",
        0.7, 1.0, 11.95, 0.65, size=14, bold=True,
    )
    label_counts = {
        row["class_name"]: row["count"] for row in audit["label_distribution"]
    }
    audit_table = pd.DataFrame(
        [
            [
                "Full shape",
                "{:,} × {}".format(audit["shape"]["rows"], audit["shape"]["columns"]),
            ],
            [
                "Legitimate (raw=1) / Phishing (raw=0)",
                "{:,} / {:,}".format(
                    label_counts["Legitimate"], label_counts["Phishing"]
                ),
            ],
            ["Missing cells", str(audit["total_missing_cells"])],
            ["Exact duplicate rows", str(audit["fully_duplicate_rows"])],
            [
                "IQR extreme flags",
                "{} columns retained for analysis".format(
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
    add_table(slide, audit_table, 0.7, 1.85, 6.0, 2.65, font_size=12)
    add_callout(
        slide, "{} predictors\nfull_features".format(full_features),
        7.15, 1.95, 5.35, 1.0, size=20,
    )
    add_callout(
        slide, "{} predictors\nurl_only_features".format(url_features),
        7.15, 3.25, 5.35, 1.0, size=20,
    )
    add_bullets(
        slide,
        [
            "Raw FILENAME, URL, Domain, TLD and Title excluded; title-match "
            "scores are not URL-only.",
            "is_phishing = 1 means Phishing (raw label = 0); raw label = 1 "
            "means Legitimate.",
            "Existing labels only; no external retrieval or private data "
            "collection.",
        ],
        0.75, 4.8, 11.7, 1.65, size=15,
    )

    slide = add_slide(presentation, "Leakage-prevention pipeline", 4)
    add_process_boxes(
        slide,
        [
            "Frozen local\narchive",
            "Full audit +\nexact deduplication",
            "Stratified\n30,000 sample",
            "Frozen split\n24k train / 6k test",
        ],
        0.65, 1.3, 12.0, 1.15, size=14,
    )
    add_process_boxes(
        slide,
        [
            "Fit medians +\nscaler on train",
            "Transform test\nwithout fitting",
            "Train models +\npost-hoc profiling",
        ],
        1.35, 3.15, 10.6, 1.15, size=15,
    )
    add_bullets(
        slide,
        [
            "Raw-label strata preserve the frozen rows; model fitting uses "
            "is_phishing with seed 42.",
            "EDA ranking uses train only; K-means is_phishing is introduced "
            "after assignment.",
            "SHA-256 checks cover source data, train, test and split indices; "
            "frozen metrics are revalidated.",
        ],
        0.8, 4.85, 11.7, 1.65, size=16,
    )

    slide = add_slide(presentation, "Algorithms used and analytical roles", 5)
    algorithm_table = pd.DataFrame(
        [
            [
                "K-means Clustering",
                "Unsupervised",
                "k = 2..8 (selected k = 3); 50 standardized predictors; "
                "no labels",
                "Discover latent risk clusters and extreme anomalies",
            ],
            [
                "Linear Regression",
                "Supervised baseline",
                "OLS thresholded at 0.5 (50 and 22 features)",
                "Benchmark linear separability and expose probability-scale "
                "limits",
            ],
            [
                "Logistic Regression",
                "Supervised linear",
                "L2-regularized lbfgs, C = 1.0 (50 and 22 features)",
                "Bounded phishing probabilities and feature-direction "
                "diagnostics",
            ],
            [
                "Nonlinear SVM (RBF)",
                "Supervised nonlinear",
                'kernel="rbf", C = 1.0, gamma="scale" (50 and 22 features)',
                "Capture nonlinear interactions and compare full versus "
                "URL-only",
            ],
        ],
        columns=["Algorithm", "Type", "Key Setup", "Analytical Role in Study"],
    )
    add_table(slide, algorithm_table, 0.45, 1.2, 12.45, 4.65, font_size=11)
    add_callout(
        slide,
        "EDA links all four algorithms: profiles reveal structure, linear "
        "models diagnose signal, and RBF SVM tests nonlinear URL-only screening.",
        0.75, 6.1, 11.8, 0.65, size=14,
    )

    slide = add_slide(presentation, "Class distribution remains aligned", 6)
    add_image_contain(
        slide, final_assets / "class_distribution.png", 0.65, 1.15, 12.0, 4.7
    )
    train_distribution = split["label_distribution"]["train"]
    test_distribution = split["label_distribution"]["test"]
    add_callout(
        slide,
        "Train: {:,} legitimate / {:,} phishing".format(
            train_distribution["0"]["count"], train_distribution["1"]["count"]
        ),
        0.75, 6.0, 5.8, 0.65, size=15,
    )
    add_callout(
        slide,
        "Test: {:,} legitimate / {:,} phishing".format(
            test_distribution["0"]["count"], test_distribution["1"]["count"]
        ),
        6.8, 6.0, 5.8, 0.65, size=15,
    )

    slide = add_slide(presentation, "EDA: class effects and distributions", 7)
    add_image_contain(
        slide, artifacts / "eda" / "key_feature_distributions.png",
        0.35, 1.1, 6.25, 5.3,
    )
    add_image_contain(
        slide, artifacts / "eda" / "class_boxplots.png",
        6.72, 1.1, 6.25, 5.3,
    )
    effects = eda["top_train_class_effects"][:3]
    effect_text = "  |  ".join(
        "{} d = {:.4f}".format(effect["feature"], effect["cohens_d"])
        for effect in effects
    )
    add_text(
        slide, "Lower in Phishing: " + effect_text,
        0.7, 6.5, 12.0, 0.4, size=14, bold=True,
    )

    slide = add_slide(
        presentation, "EDA: correlation and multicollinearity", 8
    )
    add_image_contain(
        slide, artifacts / "eda" / "correlation_heatmap.png",
        0.45, 1.05, 7.55, 5.75,
    )
    pairs = eda["top_high_correlation_pairs"][:3]
    pair_text = [
        "{} + {}\nr = {:.4f}".format(
            pair["feature_1"], pair["feature_2"], pair["pearson_correlation"]
        )
        for pair in pairs
    ]
    add_bullets(
        slide,
        [
            "{} pairs exceed |r| = 0.85.".format(eda["high_correlation_pair_count"]),
            *pair_text,
            "Shared URL construction drives redundancy; coefficients are not "
            "independent causal effects.",
        ],
        8.25, 1.35, 4.55, 4.9, size=15,
    )

    slide = add_slide(presentation, "K-means: Elbow and Silhouette", 9)
    add_image_contain(
        slide, artifacts / "kmeans" / "elbow.png", 0.45, 1.15, 6.15, 4.75
    )
    add_image_contain(
        slide, artifacts / "kmeans" / "silhouette.png", 6.75, 1.15, 6.15, 4.75
    )
    selection = kmeans["selection"]
    add_callout(
        slide,
        "Selected k = {}  |  Elbow k = {}  |  Best Silhouette k = {}; "
        "k = 2 and k = 3 tie at displayed precision".format(
            selection["selected_k"], selection["elbow_k"],
            selection["silhouette_best_k"],
        ),
        0.75, 6.05, 11.8, 0.7, size=15,
    )

    slide = add_slide(
        presentation, "K-means: broad profiles and an extreme micro-cluster", 10
    )
    risk_display = risk[[
        "cluster", "train_count", "train_phishing_rate", "test_count",
        "test_phishing_rate",
    ]].copy()
    risk_display.columns = [
        "Cluster", "Train n", "Train phishing", "Test n", "Test phishing",
    ]
    for column in ["Train phishing", "Test phishing"]:
        risk_display[column] = risk_display[column].map(
            lambda value: "{:.3f}%".format(value * 100)
        )
    add_table(slide, risk_display, 0.7, 1.15, 11.95, 1.9, font_size=13)
    high_risk = risk.loc[risk["cluster"] == 2].iloc[0]
    low_risk = risk.loc[risk["cluster"] == 0].iloc[0]
    micro = risk.loc[risk["cluster"] == 1].iloc[0]
    micro_means = cluster_means.loc[cluster_means["cluster"] == 1].iloc[0]
    add_bullets(
        slide,
        [
            "Cluster 2: broad high-risk profile; {:.3f}% train and {:.3f}% "
            "test phishing.".format(
                high_risk["train_phishing_rate"] * 100,
                high_risk["test_phishing_rate"] * 100,
            ),
            "Cluster 0: broad low-risk profile; {:.3f}% train and {:.3f}% "
            "test phishing.".format(
                low_risk["train_phishing_rate"] * 100,
                low_risk["test_phishing_rate"] * 100,
            ),
        ],
        0.75, 3.35, 6.0, 2.1, size=16,
    )
    add_callout(
        slide,
        "Cluster 1: train n = {}, test n = {}\n"
        "Mean {:,.0f} URL digits and {:,.0f} obfuscated characters\n"
        "Observed phishing = 100%, but n is too small for a stable risk label".format(
            int(micro["train_count"]), int(micro["test_count"]),
            micro_means["NoOfDegitsInURL"], micro_means["NoOfObfuscatedChar"],
        ),
        7.05, 3.35, 5.55, 2.1, size=15,
    )
    add_text(
        slide,
        "Treat the micro-cluster as an anomaly-review queue, not a stable "
        "population or classifier output.",
        0.75, 5.95, 11.8, 0.6, size=15, bold=True,
    )

    slide = add_slide(
        presentation, "Linear Regression: baseline and probability limits", 11
    )
    add_image_contain(
        slide, final_assets / "linear_out_of_range.png", 0.45, 1.15, 7.5, 4.75
    )
    linear_display = linear[[
        "feature_set", "outside_0_1_count", "outside_0_1_percentage",
    ]].copy()
    linear_display.columns = ["Features", "Out-of-range n", "Out-of-range %"]
    linear_display["Features"] = linear_display["Features"].map(FEATURE_NAMES)
    linear_display["Out-of-range %"] = linear_display["Out-of-range %"].map(
        lambda value: "{:.2f}%".format(value)
    )
    add_table(slide, linear_display, 8.15, 1.4, 4.65, 1.5, font_size=12)
    add_bullets(
        slide,
        [
            "Full F1 = {:.6f}; URL-only F1 = {:.6f}.".format(
                full_linear["f1"], url_linear["f1"]
            ),
            "Full features reduce missed phishing (FN) from {} to {}; FP = 0.".format(
                int(url_linear["fn"]), int(full_linear["fn"])
            ),
            "Ordinary least squares is unbounded and does not model a "
            "Bernoulli probability scale.",
        ],
        8.2, 3.25, 4.5, 2.85, size=15,
    )

    slide = add_slide(presentation, "Logistic Regression: coefficient diagnostics", 12)
    add_image_contain(
        slide, artifacts / "models" / "logistic_coefficients.png",
        0.45, 1.05, 12.4, 4.85,
    )
    similarity = coefficients[
        coefficients["feature"] == "URLSimilarityIndex"
    ].set_index("feature_set")["coefficient"]
    add_callout(
        slide,
        "URLSimilarityIndex: negative in both models\n"
        "Full {:.4f}  |  URL-only {:.4f}".format(
            similarity["full_features"], similarity["url_only_features"]
        ),
        0.65, 5.95, 5.85, 0.8, size=14,
    )
    add_callout(
        slide,
        "IsHTTPS is also negative: dataset association, NOT causal evidence "
        "of legitimacy or protection",
        6.8, 5.95, 5.85, 0.8, size=14,
    )

    slide = add_slide(presentation, "Nonlinear RBF SVM: key findings", 13)
    svm_display = _svm_rows(comparison, training)
    add_table(slide, svm_display, 0.4, 1.1, 12.55, 1.65, font_size=11)
    svm_runs = {
        run["feature_set"]: run["details"]
        for run in training["runs"]
        if run["model"] == "nonlinear_svm_rbf"
    }
    full_sv = svm_runs["full_features"]["total_support_vectors"]
    url_sv = svm_runs["url_only_features"]["total_support_vectors"]
    sv_reduction = (full_sv - url_sv) / full_sv * 100
    add_callout(
        slide,
        "{:.1f}% fewer support vectors\n{} versus {}".format(
            sv_reduction, url_sv, full_sv
        ),
        0.65, 3.15, 3.85, 1.1, size=18,
    )
    add_callout(
        slide,
        "Half the false negatives\n{} versus {}".format(
            int(url_svm["fn"]), int(full_svm["fn"])
        ),
        4.75, 3.15, 3.85, 1.1, size=18,
    )
    add_callout(
        slide,
        "Zero false positives\nin both configurations",
        8.85, 3.15, 3.85, 1.1, size=18,
    )
    add_bullets(
        slide,
        [
            "The 22 URL-only features support the strongest observed "
            "first-stage candidate.",
            "ROC-AUC uses uncalibrated decision_function scores, not "
            "probability estimates.",
            "Near-ceiling performance still requires drift monitoring and "
            "external validation.",
        ],
        0.8, 4.75, 11.7, 1.65, size=16,
    )

    slide = add_slide(
        presentation, "Supervised comparison on the same 6,000-row test set", 14
    )
    model_table = comparison[[
        "feature_set", "model", "accuracy", "f1", "roc_auc", "fp", "fn",
    ]].copy()
    model_table.columns = [
        "Features", "Model", "Accuracy", "F1", "ROC-AUC", "FP", "FN",
    ]
    for column in ["Accuracy", "F1", "ROC-AUC"]:
        model_table[column] = model_table[column].map(
            lambda value: "{:.6f}".format(value)
        )
    model_table["Features"] = model_table["Features"].map(FEATURE_NAMES)
    model_table["Model"] = model_table["Model"].map(MODEL_NAMES)
    add_table(slide, model_table, 0.45, 1.05, 12.45, 3.25, font_size=11)
    add_image_contain(
        slide, final_assets / "model_f1_comparison.png", 1.0, 4.4, 11.3, 2.35
    )

    slide = add_slide(
        presentation, "Confusion matrices: zero false positives on test", 15
    )
    add_image_contain(
        slide, artifacts / "evaluation" / "confusion_matrices.png",
        0.65, 1.0, 12.0, 5.3,
    )
    add_callout(
        slide,
        "All six models: FP = 0 and TN = {:,}  |  FN ranges from {} to {} "
        "among {:,} Phishing records".format(
            int(comparison["tn"].iloc[0]), int(comparison["fn"].min()),
            int(comparison["fn"].max()), test_distribution["1"]["count"],
        ),
        0.75, 6.4, 11.8, 0.55, size=14,
    )

    slide = add_slide(presentation, "ROC curves and representation tradeoffs", 16)
    add_image_contain(
        slide, artifacts / "evaluation" / "roc_curves.png",
        0.35, 1.15, 8.1, 5.35,
    )
    add_bullets(
        slide,
        [
            "URL-only RBF SVM: F1 {:.6f}, ROC-AUC {:.6f}, {} FN / {} FP.".format(
                url_svm["f1"], url_svm["roc_auc"], int(url_svm["fn"]),
                int(url_svm["fp"]),
            ),
            "Full features help Linear most: {} fewer FN.".format(
                int(url_linear["fn"] - full_linear["fn"])
            ),
            "Full Logistic has {} FN versus {} with URL-only.".format(
                int(full_logistic["fn"]), int(url_logistic["fn"])
            ),
            "Full RBF SVM has {} FN versus {} with URL-only.".format(
                int(full_svm["fn"]), int(url_svm["fn"])
            ),
            "SVM uses decision scores, not calibrated probabilities; a few "
            "cases can change rankings.",
        ],
        8.65, 1.35, 4.2, 4.85, size=15,
    )

    slide = add_slide(
        presentation, "Linkages across algorithms and two-stage screening", 17
    )
    add_callout(
        slide,
        "EDA + Logistic Regression\n"
        "URLSimilarityIndex, social/copyright/description and HTTPS signals\n"
        "align across class effects, coefficients and broad risk profiles",
        0.65, 1.1, 6.0, 1.1, size=13,
    )
    add_callout(
        slide,
        "K-means micro-cluster\n"
        "Extreme URL counts create a manual anomaly-review queue;\n"
        "tiny support is not a stable risk category",
        6.85, 1.1, 5.85, 1.1, size=13,
    )
    add_process_boxes(
        slide,
        [
            "Stage 1: URL-only RBF SVM\n22 features; lightweight screen",
            "Score + uncertainty\n+ FN/FP cost policy",
            "Stage 2: Full 50-feature model\nambiguous / high-FN-cost cases",
        ],
        0.7, 2.65, 11.95, 1.25, size=13,
    )
    add_bullets(
        slide,
        [
            "Linear Regression establishes separability but its unbounded "
            "scores motivate Logistic and nonlinear alternatives.",
            "Logistic provides probabilities; RBF SVM captures interactions; "
            "K-means routes extreme profiles to review.",
        ],
        0.8, 4.35, 11.7, 1.25, size=15,
    )
    add_callout(
        slide,
        "Tune uncertainty bands and thresholds ONLY by cross-validation "
        "within the 24,000 training rows — never on test",
        0.75, 5.9, 11.8, 0.75, size=15,
    )

    slide = add_slide(
        presentation, "Limitations, conclusions and actionable next steps", 18
    )
    add_text(slide, "Limitations", 0.75, 1.15, 5.8, 0.4, size=21, bold=True)
    add_bullets(
        slide,
        [
            "Static sampling and label bias; possible near-duplicates across "
            "random splits.",
            "Temporal drift in attacker and legitimate-site behavior.",
            "No temporal, domain-grouped, external or prospective validation.",
            "SVM scores are uncalibrated; associations are non-causal.",
        ],
        0.75, 1.7, 5.85, 3.25, size=15,
    )
    add_text(
        slide, "Conclusive remarks and actions", 6.85, 1.15, 5.75, 0.4,
        size=21, bold=True,
    )
    add_bullets(
        slide,
        [
            "Lead with URL-only RBF SVM on current evidence; retain full "
            "features for second-stage review.",
            "Select thresholds and calibration by train-internal validation "
            "only.",
            "Run external or temporal validation before deployment.",
            "Monitor drift, FP/FN costs and calibration; maintain rollback "
            "procedures.",
        ],
        6.85, 1.7, 5.75, 3.5, size=15,
    )
    add_callout(
        slide,
        "Reproducible evidence is strong — deployment still requires "
        "independent validation",
        0.75, 5.75, 11.8, 0.8, size=17,
    )

    validate_presentation(presentation)
    output_path = root / "Presentation.pptx"
    presentation.save(output_path)
    return output_path, len(presentation.slides)
