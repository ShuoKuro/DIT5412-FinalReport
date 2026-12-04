from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
from zipfile import ZipFile

import pandas as pd

SUPPORTED_SUFFIXES = (".csv", ".zip")


@dataclass
class LoadedDataset:
    frame: pd.DataFrame
    path: Path
    archive_member: Optional[str]


def discover_dataset(
    project_root: Union[str, Path],
    explicit_path: Optional[Union[str, Path]] = None,
) -> Path:
    root = Path(project_root).expanduser().resolve()
    if explicit_path is not None:
        path = Path(explicit_path).expanduser()
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError("Dataset file does not exist: {}".format(path))
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError("Dataset must be a .csv or .zip file: {}".format(path))
        return path

    candidates = []
    for suffix in SUPPORTED_SUFFIXES:
        candidates.extend(root.glob("*" + suffix))
        data_dir = root / "data"
        if data_dir.is_dir():
            candidates.extend(data_dir.rglob("*" + suffix))

    candidates = sorted({path.resolve() for path in candidates if path.is_file()})
    if not candidates:
        raise FileNotFoundError(
            "No local .csv or .zip dataset was found in {0} or {0}/data. "
            "Place the fixed PhiUSIIL file there, or pass --data-path.".format(root)
        )
    if len(candidates) > 1:
        listing = "\n".join("- {}".format(path) for path in candidates)
        raise ValueError(
            "Multiple candidate datasets were found. Select one with --data-path:\n"
            + listing
        )
    return candidates[0]


def load_dataset(path: Union[str, Path]) -> LoadedDataset:
    source_path = Path(path).expanduser().resolve()
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source_path, low_memory=False)
        member = None
    elif suffix == ".zip":
        with ZipFile(source_path) as archive:
            members = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith(".csv")
                and not name.endswith("/")
                and "__MACOSX" not in Path(name).parts
            )
            if len(members) != 1:
                raise ValueError(
                    "The ZIP must contain exactly one CSV; found {} in {}.".format(
                        len(members), source_path
                    )
                )
            member = members[0]
            with archive.open(member) as csv_file:
                frame = pd.read_csv(csv_file, low_memory=False)
    else:
        raise ValueError("Dataset must be a .csv or .zip file: {}".format(source_path))

    if frame.empty:
        raise ValueError("The dataset is empty: {}".format(source_path))
    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError("Duplicate column names are not supported: {}".format(duplicated))
    frame = frame.reset_index(drop=True)
    return LoadedDataset(frame=frame, path=source_path, archive_member=member)


def sha256_file(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
