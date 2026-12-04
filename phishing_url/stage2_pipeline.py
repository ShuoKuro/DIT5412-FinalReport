from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from .cluster_profiles import ClusterProfiles, profile_clusters
from .config import (
    EDA_TOP_FEATURES,
    HIGH_CORRELATION_THRESHOLD,
    K_SELECTION_SILHOUETTE_TOLERANCE,
    KMEANS_K_VALUES,
    KMEANS_N_INIT,
    RANDOM_SEED,
    SILHOUETTE_SAMPLE_SIZE,
)
from .eda import EdaResult, analyze_eda
from .eda_plots import plot_class_boxplots, plot_correlation_heatmap, plot_key_distributions
from .kmeans import (
    KMeansEvaluation,
    PreprocessingResult,
    evaluate_k_values,
    fit_train_preprocessing,
)
from .kmeans_plots import plot_elbow, plot_silhouette
from .reports import write_csv, write_json
from .stage2_data import Stage2Inputs, load_stage2_inputs


@dataclass
class Stage2Result:
    inputs: Stage2Inputs
    eda: EdaResult
    preprocessing: PreprocessingResult
    evaluation: KMeansEvaluation
    selected_k: int
    profiles: ClusterProfiles
    metadata: dict
    output_files: List[Path]


def run_stage2_pipeline(
    project_root: Union[str, Path] = ".",
    top_features: int = EDA_TOP_FEATURES,
    k_values=KMEANS_K_VALUES,
    selected_k: Optional[int] = None,
    random_seed: int = RANDOM_SEED,
    n_init: int = KMEANS_N_INIT,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
    correlation_threshold: float = HIGH_CORRELATION_THRESHOLD,
) -> Stage2Result:
    candidate_k_values = sorted(set(int(k) for k in k_values))
    inputs = load_stage2_inputs(project_root)
    eda = analyze_eda(inputs, top_features, correlation_threshold)
    preprocessing = fit_train_preprocessing(inputs)
    evaluation = evaluate_k_values(
        train_scaled=preprocessing.train,
        k_values=candidate_k_values,
        random_seed=random_seed,
        n_init=n_init,
        silhouette_sample_size=silhouette_sample_size,
        selection_tolerance=K_SELECTION_SILHOUETTE_TOLERANCE,
    )
    chosen_k = evaluation.recommended_k if selected_k is None else int(selected_k)
    if chosen_k not in evaluation.models:
        raise ValueError(
            "selected_k={} was not evaluated; choose from {}.".format(
                chosen_k, sorted(evaluation.models)
            )
        )
    model = evaluation.models[chosen_k]
    train_clusters = model.predict(preprocessing.train)
    test_clusters = model.predict(preprocessing.test)
    profiles = profile_clusters(
        inputs=inputs,
        train_scaled=preprocessing.train,
        train_clusters=train_clusters,
        test_clusters=test_clusters,
        n_clusters=chosen_k,
    )

    root = inputs.project_root
    eda_dir = root / "artifacts" / "eda"
    kmeans_dir = root / "artifacts" / "kmeans"
    metadata = {
        "dataset_sha256": inputs.audit_summary.get("dataset_sha256"),
        "train_rows": int(len(inputs.train)),
        "test_rows": int(len(inputs.test)),
        "feature_count": len(inputs.features),
        "features": inputs.features,
        "label_used_for_fitting": False,
        "label_usage": profiles.risk_summary["label_usage"],
        "random_seed": random_seed,
        "n_init": n_init,
        "candidate_k_values": candidate_k_values,
        "silhouette_sample_size": min(
            len(inputs.train), max(silhouette_sample_size, max(candidate_k_values) + 1)
        ),
        "selection": {
            "elbow_k": evaluation.elbow_k,
            "silhouette_best_k": evaluation.silhouette_best_k,
            "recommended_k": evaluation.recommended_k,
            "selected_k": chosen_k,
            "selected_k_was_overridden": selected_k is not None,
            "rule": (
                "Among candidates within 0.02 absolute Silhouette of the best score, "
                "choose the k closest to the Elbow; break ties with the smaller k."
            ),
        },
        "preprocessing": preprocessing.metadata,
        "risk_summary": profiles.risk_summary,
    }
    output_files = [
        write_csv(eda.class_distribution, eda_dir / "class_distribution.csv"),
        write_csv(eda.numeric_summary, eda_dir / "numeric_feature_summary.csv"),
        write_csv(eda.feature_effects, eda_dir / "feature_class_effects.csv"),
        write_csv(
            eda.correlation_matrix.rename_axis("feature").reset_index(),
            eda_dir / "correlation_matrix.csv",
        ),
        write_csv(eda.high_correlation_pairs, eda_dir / "high_correlation_pairs.csv"),
        write_json(eda_dir / "eda_summary.json", eda.summary),
        plot_key_distributions(
            inputs, eda.key_features, eda_dir / "key_feature_distributions.png"
        ),
        plot_class_boxplots(inputs, eda.key_features, eda_dir / "class_boxplots.png"),
        plot_correlation_heatmap(
            eda.correlation_matrix, eda_dir / "correlation_heatmap.png"
        ),
        write_csv(evaluation.metrics, kmeans_dir / "k_metrics.csv"),
        plot_elbow(
            evaluation.metrics,
            evaluation.elbow_k,
            chosen_k,
            kmeans_dir / "elbow.png",
        ),
        plot_silhouette(
            evaluation.metrics,
            evaluation.silhouette_best_k,
            chosen_k,
            kmeans_dir / "silhouette.png",
        ),
        write_csv(profiles.sizes, kmeans_dir / "cluster_sizes.csv"),
        write_csv(
            profiles.raw_means.rename_axis("cluster").reset_index(),
            kmeans_dir / "cluster_feature_means.csv",
        ),
        write_csv(
            profiles.standardized_means.rename_axis("cluster").reset_index(),
            kmeans_dir / "cluster_standardized_means.csv",
        ),
        write_csv(profiles.risk_rates, kmeans_dir / "cluster_risk_rates.csv"),
        write_csv(profiles.key_features, kmeans_dir / "cluster_key_features.csv"),
        write_csv(profiles.assignments, kmeans_dir / "cluster_assignments.csv"),
        write_json(kmeans_dir / "kmeans_metadata.json", metadata),
    ]
    return Stage2Result(
        inputs=inputs,
        eda=eda,
        preprocessing=preprocessing,
        evaluation=evaluation,
        selected_k=chosen_k,
        profiles=profiles,
        metadata=metadata,
        output_files=output_files,
    )
