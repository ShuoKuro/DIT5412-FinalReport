from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Union
from zipfile import ZipFile

import fitz
import nbformat
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from pptx import Presentation

from .data import sha256_file
from .final_execution import execute_notebook
from .final_notebook import NOTEBOOK_FILENAME, count_notebook_markdown_words
from .final_pdf import export_notebook_pdf
from .labels import validate_target_raw_consistency
from .presentation import build_presentation
from .pptx_layout import validate_presentation
from .reports import write_json

FORBIDDEN_PDF_TEXT = (
    "FINAL_NOTEBOOK_VALIDATION_PASSED",
    "frozen-reference validation: PASS",
    "Stage timings",
    "Error outputs at execution start",
    "Stage 1 seconds",
    "nan%",
    "Traceback",
    "/Users/",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _pdf_checks(pdf_path: Path) -> dict:
    bounds_violations = []
    blank_pages = []
    with fitz.open(pdf_path) as document:
        page_count = len(document)
        text_parts = []
        for page_index, page in enumerate(document, start=1):
            text = page.get_text()
            text_parts.append(text)
            images = page.get_image_info()
            if not text.strip() and not images:
                blank_pages.append(page_index)
            for block in page.get_text("blocks"):
                x0, y0, x1, y1 = block[:4]
                if x0 < -1 or y0 < -1 or x1 > page.rect.width + 1 or y1 > page.rect.height + 1:
                    bounds_violations.append(
                        {"page": page_index, "type": "text", "bbox": [x0, y0, x1, y1]}
                    )
            for image in images:
                x0, y0, x1, y1 = image["bbox"]
                if x0 < -1 or y0 < -1 or x1 > page.rect.width + 1 or y1 > page.rect.height + 1:
                    bounds_violations.append(
                        {"page": page_index, "type": "image", "bbox": [x0, y0, x1, y1]}
                    )
        full_text = "\n".join(text_parts)
    forbidden_found = [text for text in FORBIDDEN_PDF_TEXT if text in full_text]
    _require(not forbidden_found, "PDF contains forbidden debug text: {}".format(forbidden_found))
    normalized_text = " ".join(full_text.split())
    for required_text in (
        "Course: DIT5412",
        "Data Science",
        "December 2026",
        "UCI Machine Learning Repository",
        "PhiUSIIL Phishing URL Dataset",
        "Python Code Cell",
        "run_pipeline",
        "run_stage2_pipeline",
        "run_supervised_pipeline",
        "Fok Ho Yin",
        "Yeung Chun kit",
        "Chu Lok Hang",
        "Au-Yeung Man Ching Rachel",
    ):
        _require(
            required_text in normalized_text,
            "PDF is missing course/group information: " + required_text,
        )
    code_cell_count = full_text.count("Python Code Cell")
    _require(code_cell_count == 12, "PDF does not contain all 12 Python code cells.")
    missing_captions = [
        "Table {}.".format(number)
        for number in range(1, 18)
        if "Table {}.".format(number) not in normalized_text
    ]
    _require(
        not missing_captions,
        "PDF is missing numbered table captions: {}".format(missing_captions),
    )
    _require(
        not bounds_violations,
        "PDF content exceeds page bounds: {}".format(bounds_violations[:3]),
    )
    _require(not blank_pages, "PDF contains blank pages: {}".format(blank_pages))
    return {
        "status": "PASS",
        "page_count": page_count,
        "python_code_cell_count": code_cell_count,
        "numbered_table_caption_count": 17,
        "page_bounds_violations": 0,
        "blank_pages": 0,
        "forbidden_text_found": [],
    }


def render_pdf_previews(pdf_path: Path, output_dir: Path) -> list:
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths = []
    thumbnails = []
    with fitz.open(pdf_path) as document:
        for index, page in enumerate(document):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(0.65, 0.65), alpha=False)
            thumbnail = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            thumbnails.append(thumbnail)
            if index in {0, len(document) // 2, len(document) - 1}:
                full = page.get_pixmap(matrix=fitz.Matrix(1.35, 1.35), alpha=False)
                path = output_dir / "page_{:02d}.png".format(index + 1)
                full.save(path)
                rendered_paths.append(path)
        columns = 3
        rows = math.ceil(len(thumbnails) / columns)
        margin = 18
        label_height = 24
        cell_width = max(image.width for image in thumbnails) + margin * 2
        cell_height = max(image.height for image in thumbnails) + margin * 2 + label_height
        sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "#D9DEE5")
        draw = ImageDraw.Draw(sheet)
        for index, thumbnail in enumerate(thumbnails):
            x = (index % columns) * cell_width + margin
            y = (index // columns) * cell_height + margin + label_height
            sheet.paste(thumbnail, (x, y))
            draw.text((x, y - label_height + 4), "Page {}".format(index + 1), fill="#17365D")
        contact_path = output_dir / "pdf_contact_sheet.png"
        sheet.save(contact_path)
        rendered_paths.append(contact_path)
    return rendered_paths


def _compare_records(
    actual: pd.DataFrame,
    expected_records: list,
    keys: list,
    values: list,
    label: str,
) -> None:
    expected = pd.DataFrame(expected_records)
    actual_sorted = actual.sort_values(keys).reset_index(drop=True)
    expected_sorted = expected.sort_values(keys).reset_index(drop=True)
    _require(len(actual_sorted) == len(expected_sorted), label + ": row-count mismatch")
    for key in keys:
        _require(
            actual_sorted[key].tolist() == expected_sorted[key].tolist(),
            label + ": key mismatch in " + key,
        )
    for value in values:
        np.testing.assert_allclose(
            actual_sorted[value].to_numpy(dtype=float),
            expected_sorted[value].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-12,
            err_msg=label + ": frozen-reference mismatch in " + value,
        )


def _validate_frozen_artifacts(root: Path, reference: dict) -> dict:
    hash_paths = {
        "dataset_sha256": root / "data" / "phiusiil.zip",
        "train_sha256": root / "processed" / "train.csv",
        "test_sha256": root / "processed" / "test.csv",
        "split_indices_sha256": root / "processed" / "split_indices.csv",
    }
    actual_hashes = {key: sha256_file(path) for key, path in hash_paths.items()}
    for key, actual in actual_hashes.items():
        _require(actual == reference[key], "Frozen hash mismatch: " + key)

    feature_config = json.loads((root / "artifacts" / "feature_config.json").read_text(encoding="utf-8"))
    _require(feature_config["label_column"] == "is_phishing", "The modeling target is not is_phishing.")
    _require(feature_config["raw_label_column"] == "label", "The raw label column changed.")
    _require(feature_config["dataset_sha256"] == reference["dataset_sha256"], "Feature-config dataset hash mismatch.")
    _require(len(feature_config["full_features"]) == 50, "Full feature count is not 50.")
    _require(len(feature_config["url_only_features"]) == 22, "URL-only feature count is not 22.")
    _require("URLTitleMatchScore" not in feature_config["url_only_features"], "URLTitleMatchScore leaked into URL-only features.")
    _require(
        len(feature_config["full_features"]) == reference["feature_counts"]["full_features"]
        and len(feature_config["url_only_features"]) == reference["feature_counts"]["url_only_features"],
        "Feature counts differ from the frozen reference.",
    )

    split_metadata = json.loads((root / "processed" / "split_metadata.json").read_text(encoding="utf-8"))
    for key, expected in reference["split"].items():
        _require(split_metadata[key] == expected, "Frozen split mismatch: " + key)
    frames = {}
    for split_name in ("train", "test"):
        frame = pd.read_csv(
            root / "processed" / "{}.csv".format(split_name),
            usecols=["label", "is_phishing", "_source_row_id"],
        )
        validate_target_raw_consistency(frame, "label", "is_phishing")
        _require(
            len(frame) == reference["split"][split_name + "_rows"],
            "Frozen row-count mismatch: " + split_name,
        )
        frames[split_name] = frame
    overlap = set(frames["train"]["_source_row_id"]) & set(frames["test"]["_source_row_id"])
    _require(not overlap, "Train/test source identifiers overlap.")

    audit = json.loads((root / "artifacts" / "audit" / "audit_summary.json").read_text(encoding="utf-8"))
    for key, expected in reference["audit"].items():
        _require(audit[key] == expected, "Frozen audit mismatch: " + key)

    comparison = pd.read_csv(root / "artifacts" / "evaluation" / "model_comparison.csv")
    _compare_records(
        comparison,
        reference["models"]["comparison"],
        ["feature_set", "model"],
        ["feature_count", "accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"],
        "Model comparison",
    )
    linear = pd.read_csv(root / "artifacts" / "models" / "linear_prediction_diagnostics.csv")
    _compare_records(
        linear,
        reference["models"]["linear_diagnostics"],
        ["feature_set"],
        [
            "test_rows", "below_0_count", "below_0_percentage", "above_1_count",
            "above_1_percentage", "outside_0_1_count", "outside_0_1_percentage",
            "prediction_min", "prediction_max",
        ],
        "Linear diagnostics",
    )
    k_metrics = pd.read_csv(root / "artifacts" / "kmeans" / "k_metrics.csv")
    _compare_records(
        k_metrics,
        reference["kmeans"]["metrics"],
        ["k"],
        ["inertia_sse", "silhouette", "elbow_distance"],
        "K-means metrics",
    )
    risk_rates = pd.read_csv(root / "artifacts" / "kmeans" / "cluster_risk_rates.csv")
    _compare_records(
        risk_rates,
        reference["kmeans"]["cluster_risk_rates"],
        ["cluster"],
        [
            "train_count", "train_phishing_rate", "test_count", "test_phishing_rate",
            "sample_count", "sample_phishing_rate",
        ],
        "Cluster risk rates",
    )
    kmeans_metadata = json.loads((root / "artifacts" / "kmeans" / "kmeans_metadata.json").read_text(encoding="utf-8"))
    _require(
        kmeans_metadata["selection"] == reference["kmeans"]["selection"],
        "K-means selection differs from the frozen reference.",
    )

    numeric_summary = pd.read_csv(root / "artifacts" / "eda" / "numeric_feature_summary.csv")
    train_columns = {
        "train_count", "train_finite_count", "train_mean", "train_std", "train_min",
        "train_q1", "train_median", "train_q3", "train_max",
    }
    _require(train_columns.issubset(numeric_summary.columns), "Train-only EDA columns are missing.")
    _require(
        numeric_summary["train_count"].eq(24000).all(),
        "Train-only EDA row count is not 24,000 for every feature.",
    )
    return {
        "status": "PASS",
        "hashes": actual_hashes,
        "full_feature_count": 50,
        "url_only_feature_count": 22,
        "url_title_match_excluded": True,
        "raw_target_consistency_valid": True,
        "train_test_source_overlap": 0,
        "model_comparison_matches": True,
        "linear_diagnostics_match": True,
        "kmeans_metrics_match": True,
        "cluster_risk_rates_match": True,
        "train_only_eda_valid": True,
    }


def _notebook_checks(notebook_path: Path) -> dict:
    notebook = nbformat.read(str(notebook_path), as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    errors = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    streams = [
        output
        for cell in code_cells
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    ]
    _require(not errors, "Notebook contains error outputs.")
    _require(not streams, "Notebook contains terminal or debug stream outputs.")
    print_calls = []
    for index, cell in enumerate(code_cells, start=1):
        tree = ast.parse(cell.source)
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
            for node in ast.walk(tree)
        ):
            print_calls.append(index)
    _require(not print_calls, "Notebook code cells contain print calls: {}".format(print_calls))
    _require("/Users/" not in json.dumps(notebook), "Notebook contains a local absolute path.")
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        _require(index > 0, "The first Notebook cell cannot be unexplained code.")
        _require(
            notebook.cells[index - 1].cell_type == "markdown",
            "Code cell {} has no immediately preceding Markdown explanation.".format(index),
        )
        longest_line = max(
            (len(line) for line in cell.source.splitlines()), default=0
        )
        _require(
            longest_line <= 88,
            "Notebook code cell {} exceeds the 88-character line limit.".format(index),
        )
    word_count = count_notebook_markdown_words(notebook_path)
    _require(word_count > 1000, "Markdown threshold failed.")
    return {
        "status": "PASS",
        "code_cell_count": len(code_cells),
        "max_code_line_length": max(
            len(line) for cell in code_cells for line in cell.source.splitlines()
        ),
        "error_output_count": 0,
        "stream_output_count": 0,
        "print_call_count": 0,
        "markdown_english_word_count": word_count,
        "markdown_threshold_exceeded": True,
    }


def _presentation_checks(pptx_path: Path) -> dict:
    presentation = Presentation(str(pptx_path))
    validate_presentation(presentation)
    _require(len(presentation.slides) <= 20, "Presentation exceeds 20 slides.")
    _require(len(presentation.slides) == 18, "Presentation must contain 18 slides.")
    text_parts = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                text_parts.append(shape.text)
            if shape.has_table:
                for row in shape.table.rows:
                    text_parts.extend(cell.text for cell in row.cells)
    normalized_text = " ".join(" ".join(text_parts).split())
    for required_text in (
        "DIT5412",
        "Data Science",
        "2026",
        "UCI",
        "PhiUSIIL",
        "K-means",
        "Linear Regression",
        "Logistic Regression",
        "RBF SVM",
        "December 6, 2026",
        "Prasad & Chandra, 2023",
    ):
        _require(
            required_text in normalized_text,
            "Presentation is missing rubric content: " + required_text,
        )
    with ZipFile(pptx_path) as package:
        corrupt_member = package.testzip()
        local_path_member = next(
            (name for name in package.namelist() if b"/Users/" in package.read(name)),
            None,
        )
    _require(not corrupt_member, "PPTX package is corrupt: {}".format(corrupt_member))
    _require(local_path_member is None, "PPTX contains a local absolute path: {}".format(local_path_member))
    return {
        "status": "PASS",
        "slide_count": len(presentation.slides),
        "within_20_slide_limit": True,
        "rubric_content_valid": True,
        "shape_bounds_valid": True,
        "shape_overlap_valid": True,
        "package_integrity_valid": True,
        "local_absolute_path_found": False,
        "sha256": sha256_file(pptx_path),
    }


def validate_final_delivery(project_root: Union[str, Path] = ".", render_previews: bool = True) -> dict:
    root = Path(project_root).resolve()
    notebook_path = root / NOTEBOOK_FILENAME
    pdf_path = root / "Final_Report.pdf"
    pptx_path = root / "Presentation.pptx"
    reference_path = root / "artifacts" / "final_delivery" / "frozen_reference.json"
    execution_path = root / "artifacts" / "final_delivery" / "execution_report.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    _require(execution.get("success") is True, "Notebook execution report is not successful.")

    frozen = _validate_frozen_artifacts(root, reference)
    notebook = _notebook_checks(notebook_path)
    pdf = _pdf_checks(pdf_path)
    presentation = _presentation_checks(pptx_path)
    preview_paths = (
        render_pdf_previews(pdf_path, root / "artifacts" / "final_delivery" / "validation")
        if render_previews
        else []
    )
    check_names = (
        "frozen_hashes",
        "feature_sets_and_labels",
        "frozen_model_and_kmeans_metrics",
        "train_only_eda",
        "notebook_execution",
        "notebook_zero_errors_streams_and_prints",
        "markdown_word_count",
        "pdf_content_and_layout",
        "presentation_integrity",
    )
    report = {
        "status": "PASS",
        "checks": {name: "PASS" for name in check_names},
        "notebook_execution": execution,
        "notebook": notebook,
        "frozen_reference": frozen,
        "pdf": pdf,
        "presentation": presentation,
        "files": {
            NOTEBOOK_FILENAME: notebook_path.stat().st_size,
            "Final_Report.pdf": pdf_path.stat().st_size,
            "Presentation.pptx": pptx_path.stat().st_size,
        },
        "preview_paths": [str(path.relative_to(root)) for path in preview_paths],
    }
    write_json(root / "artifacts" / "final_delivery" / "validation_report.json", report)
    return report


def build_complete_delivery(
    project_root: Union[str, Path] = ".",
    rebuild_presentation: bool = True,
) -> dict:
    from .final_notebook import build_notebook
    from .final_reference import REFERENCE_RELATIVE

    root = Path(project_root).resolve()
    _require((root / REFERENCE_RELATIVE).is_file(), "Frozen reference is missing; refusing to recreate it.")
    build_notebook(root)
    execute_notebook(root)
    export_notebook_pdf(root / NOTEBOOK_FILENAME, root / "Final_Report.pdf")
    if rebuild_presentation:
        build_presentation(root)
    return validate_final_delivery(root)
