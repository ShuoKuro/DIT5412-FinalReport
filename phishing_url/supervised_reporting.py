from __future__ import annotations

from .supervised_pipeline import SupervisedResult


def print_supervised_result(result: SupervisedResult) -> None:
    print("\n=== 六組模型正式測試指標 ===")
    columns = [
        "feature_set",
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "fit_seconds",
    ]
    print(
        result.comparison[columns].to_string(
            index=False,
            float_format=lambda value: "{:.5f}".format(value),
        )
    )
    print("\n=== full_features 相對 url_only_features 的差異 ===")
    selected = result.feature_set_comparison[
        result.feature_set_comparison["metric"].isin(["f1", "roc_auc", "fn", "fp"])
    ]
    print(selected.to_string(index=False, float_format=lambda value: "{:.5f}".format(value)))

    print("\n=== Linear Regression 預測越界 ===")
    print(
        result.linear_diagnostics.to_string(
            index=False, float_format=lambda value: "{:.5f}".format(value)
        )
    )
    print("\n=== Logistic Regression 最大正負係數 ===")
    for feature_set in result.inputs.feature_sets:
        subset = result.coefficients[result.coefficients["feature_set"] == feature_set]
        print("{} 正向 top 5:".format(feature_set))
        print(
            subset.sort_values("coefficient", ascending=False)[
                ["feature", "coefficient", "direction"]
            ].head(5).to_string(index=False)
        )
        print("{} 負向 top 5:".format(feature_set))
        print(
            subset.sort_values("coefficient")[["feature", "coefficient", "direction"]]
            .head(5)
            .to_string(index=False)
        )

    print("\n最佳 F1: {}".format(result.summary["best_by_f1"]))
    print("最佳 ROC-AUC: {}".format(result.summary["best_by_roc_auc"]))
    print("\n=== 第三步輸出檔案 ===")
    for path in result.output_files:
        print("- {}".format(path.relative_to(result.inputs.project_root)))
