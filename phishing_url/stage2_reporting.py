from __future__ import annotations

from .stage2_pipeline import Stage2Result


def _print_feature_records(records: list) -> None:
    for record in records:
        print(
            "  - {feature}: standardized deviation={standardized_deviation:+.3f}, "
            "cluster raw mean={raw_cluster_mean:.4g}, train raw mean={raw_train_mean:.4g}".format(
                **record
            )
        )


def print_stage2_result(result: Stage2Result) -> None:
    print("\n=== EDA：類別分布 ===")
    print(result.eda.class_distribution.to_string(index=False))
    print("\nEDA 關鍵特徵（依 train 類別效果量排序）:")
    print(", ".join(result.eda.key_features))
    effect_columns = [
        "feature",
        "legitimate_mean",
        "phishing_mean",
        "cohens_d",
        "risk_direction",
    ]
    print(result.eda.feature_effects[effect_columns].head(10).to_string(index=False))
    print("\n高度共線配對（前 20 筆）:")
    if result.eda.high_correlation_pairs.empty:
        print("未達設定門檻。")
    else:
        print(result.eda.high_correlation_pairs.head(20).to_string(index=False))

    print("\n=== K-means：候選 k 指標 ===")
    metric_columns = [
        "k",
        "inertia_sse",
        "inertia_reduction_pct",
        "silhouette",
        "elbow_distance",
        "is_elbow",
        "is_silhouette_best",
        "is_recommended",
    ]
    print(
        result.evaluation.metrics[metric_columns].to_string(
            index=False, float_format=lambda value: "{:.5f}".format(value)
        )
    )
    selection = result.metadata["selection"]
    print("Elbow k: {}".format(selection["elbow_k"]))
    print("最高 Silhouette k: {}".format(selection["silhouette_best_k"]))
    print("建議 k: {}".format(selection["recommended_k"]))
    print("本次選定 k: {}".format(result.selected_k))
    print("選分規則: {}".format(selection["rule"]))

    print("\n=== 群集事後風險剖析 ===")
    rates = result.profiles.risk_rates.copy()
    for scope in ("train", "test", "sample"):
        rates[scope + "_phishing_pct"] = rates[scope + "_phishing_rate"] * 100
    print(
        rates[
            [
                "cluster",
                "train_count",
                "test_count",
                "train_phishing_pct",
                "test_phishing_pct",
                "sample_phishing_pct",
            ]
        ].to_string(index=False, float_format=lambda value: "{:.3f}".format(value))
    )
    for group, direction in (
        ("high_risk", "higher_than_train_average"),
        ("low_risk", "lower_than_train_average"),
    ):
        record = result.profiles.risk_summary[group + "_cluster"]
        print(
            "\n{}: cluster {}，train phishing rate={:.2%}，test={:.2%}".format(
                group,
                record["cluster"],
                record["train_phishing_rate"],
                record["test_phishing_rate"],
            )
        )
        print("主要{}特徵:".format("偏高" if group == "high_risk" else "偏低"))
        _print_feature_records(record[direction])
    for micro in result.profiles.risk_summary.get("micro_clusters", []):
        print(
            "\n極端微群 cluster {}：train n={}、test n={}、真實釣魚率 train={:.2%}、test={:.2%}。".format(
                micro["cluster"],
                micro["train_count"],
                micro["test_count"],
                micro["train_phishing_rate"],
                micro["test_phishing_rate"],
            )
        )
        print("樣本數不足，不命名為穩定高／低風險群；建議列為異常審查。")
    print("\n注意：is_phishing 僅用於上述事後剖析，未參與分群訓練。")

    print("\n=== 第二步輸出檔案 ===")
    for path in result.output_files:
        print("- {}".format(path.relative_to(result.inputs.project_root)))
