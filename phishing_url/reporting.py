from __future__ import annotations

import textwrap

from .pipeline import PipelineResult


def _print_wrapped(title: str, items) -> None:
    values = list(items)
    print("{} ({}):".format(title, len(values)))
    print(textwrap.fill(", ".join(values), width=110) if values else "(none)")


def _print_reasons(title: str, reasons: dict) -> None:
    print("{} ({}):".format(title, len(reasons)))
    if not reasons:
        print("(none)")
    for column, reason in reasons.items():
        print("  - {}: {}".format(column, reason))


def print_result(result: PipelineResult) -> None:
    summary = result.audit.summary
    print("\n=== 全量資料審核 ===")
    print("資料來源: {}".format(result.source_path))
    if summary["archive_member"]:
        print("ZIP 內 CSV: {}".format(summary["archive_member"]))
    print("SHA-256: {}".format(summary["dataset_sha256"]))
    print(
        "形狀: {:,} 列 x {} 欄".format(
            summary["shape"]["rows"], summary["shape"]["columns"]
        )
    )
    print("\n欄位名稱、型別與缺失值:")
    print(
        result.audit.columns[
            ["column", "dtype", "missing_count", "missing_pct", "n_unique"]
        ].to_string(index=False)
    )
    print("\n目標標籤分布:")
    print(result.audit.labels.to_string(index=False))
    print("缺失值總數: {:,}".format(summary["total_missing_cells"]))
    print("含缺失值列數: {:,}".format(summary["rows_with_missing"]))
    print("各欄缺失值: {}".format(summary["missing_by_column"] or "無"))
    print("完全重複列數（後續重複者）: {:,}".format(summary["fully_duplicate_rows"]))

    numeric = result.audit.numeric
    flagged = numeric[
        (numeric["range_violation_count"] > 0)
        | (numeric["negative_count"] > 0)
        | (numeric["infinite_count"] > 0)
        | (numeric["iqr_extreme_count"] > 0)
    ]
    print("\n數值異常篩檢（只標記，不自動移除；IQR 極端值採 3 x IQR）:")
    if flagged.empty:
        print("未觸發規則。")
    else:
        columns = [
            "column",
            "range_rule",
            "range_violation_count",
            "negative_count",
            "infinite_count",
            "iqr_extreme_count",
            "min",
            "max",
        ]
        print(flagged[columns].to_string(index=False))
    print("完整數值統計已寫入 numeric_anomalies.csv。")

    print("\n=== 特徵分類 ===")
    _print_wrapped("full_features 入選", result.features.full_features)
    _print_wrapped("url_only_features 入選", result.features.url_only_features)
    _print_reasons("所有模型共同排除", result.features.excluded_from_all)
    _print_reasons("URL-only 額外排除", result.features.excluded_from_url_only)
    _print_reasons("需要人工確認", result.features.manual_review)

    metadata = result.split.metadata
    print("\n=== 固定抽樣與切分 ===")
    print("隨機種子: {}".format(metadata["random_seed"]))
    print("去重後列數: {:,}".format(metadata["rows_after_deduplication"]))
    print("建模樣本: {:,}".format(metadata["sample_rows"]))
    print("Train: {:,}".format(metadata["train_rows"]))
    print("Test: {:,}".format(metadata["test_rows"]))
    for split_name in ("sample", "train", "test"):
        print(
            "{} 標籤分布: {}".format(
                split_name, metadata["label_distribution"][split_name]
            )
        )
    print("特徵縮放: 未執行；建模階段只能在 train 上 fit。")

    print("\n=== 輸出檔案 ===")
    for path in result.output_files:
        try:
            display_path = path.relative_to(result.project_root)
        except ValueError:
            display_path = path
        print("- {}".format(display_path))
