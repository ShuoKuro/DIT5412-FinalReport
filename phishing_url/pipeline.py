from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from .audit import AuditResult, audit_dataset
from .config import RANDOM_SEED, SAMPLE_SIZE, TEST_SIZE
from .data import discover_dataset, load_dataset, sha256_file
from .features import FeatureSelection, select_features
from .labels import (
    TARGET_COLUMN,
    coerce_raw_label,
    make_is_phishing_target,
    resolve_label_column,
)
from .reports import write_csv, write_json
from .split import SplitResult, prepare_splits


@dataclass
class PipelineResult:
    project_root: Path
    source_path: Path
    audit: AuditResult
    features: FeatureSelection
    split: SplitResult
    output_files: List[Path]


def run_pipeline(
    project_root: Union[str, Path] = ".",
    data_path: Optional[Union[str, Path]] = None,
    sample_size: int = SAMPLE_SIZE,
    test_size: float = TEST_SIZE,
    random_seed: int = RANDOM_SEED,
) -> PipelineResult:
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError("Project root does not exist: {}".format(root))

    source_path = discover_dataset(root, data_path)
    loaded = load_dataset(source_path)
    frame = loaded.frame
    dataset_sha256 = sha256_file(source_path)
    raw_label_column = resolve_label_column(frame)
    modeling_frame = frame.copy()
    modeling_frame[raw_label_column] = coerce_raw_label(frame[raw_label_column])
    modeling_target = make_is_phishing_target(frame[raw_label_column])
    modeling_frame[TARGET_COLUMN] = modeling_target

    audit = audit_dataset(
        frame=frame,
        label_column=raw_label_column,
        source_path=source_path,
        dataset_sha256=dataset_sha256,
        archive_member=loaded.archive_member,
        modeling_target=modeling_target,
    )
    features = select_features(modeling_frame, TARGET_COLUMN, raw_label_column)
    split = prepare_splits(
        frame=modeling_frame,
        label_column=TARGET_COLUMN,
        raw_label_column=raw_label_column,
        full_features=features.full_features,
        sample_size=sample_size,
        test_size=test_size,
        random_seed=random_seed,
    )
    split.metadata.update(
        {
            "source_path": str(source_path),
            "archive_member": loaded.archive_member,
            "dataset_sha256": dataset_sha256,
            "full_feature_count": len(features.full_features),
            "url_only_feature_count": len(features.url_only_features),
        }
    )

    audit_dir = root / "artifacts" / "audit"
    artifacts_dir = root / "artifacts"
    processed_dir = root / "processed"
    feature_config = {
        "dataset_sha256": dataset_sha256,
        "source_path": str(source_path),
        **features.as_dict(),
    }
    output_files = [
        write_json(audit_dir / "audit_summary.json", audit.summary),
        write_csv(audit.columns, audit_dir / "column_audit.csv"),
        write_csv(audit.numeric, audit_dir / "numeric_anomalies.csv"),
        write_csv(audit.labels, audit_dir / "label_distribution.csv"),
        write_json(artifacts_dir / "feature_config.json", feature_config),
        write_csv(features.table, artifacts_dir / "feature_classification.csv"),
        write_csv(split.indices, processed_dir / "split_indices.csv"),
        write_csv(split.train, processed_dir / "train.csv"),
        write_csv(split.test, processed_dir / "test.csv"),
        write_json(processed_dir / "split_metadata.json", split.metadata),
    ]
    return PipelineResult(
        project_root=root,
        source_path=source_path,
        audit=audit,
        features=features,
        split=split,
        output_files=output_files,
    )
