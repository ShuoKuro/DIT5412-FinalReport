from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Union

import nbformat

from .final_notebook import NOTEBOOK_FILENAME, count_notebook_markdown_words
from .reports import write_json


def execute_notebook(project_root: Union[str, Path] = ".", timeout: int = 1200) -> dict:
    root = Path(project_root).resolve()
    notebook_path = root / NOTEBOOK_FILENAME
    output_dir = root / "artifacts" / "final_delivery"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "nbconvert.log"
    command = [
        sys.executable,
        "-m",
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        str(notebook_path),
        "--ExecutePreprocessor.timeout={}".format(timeout),
        "--ExecutePreprocessor.kernel_name=python3",
    ]
    environment = os.environ.copy()
    local_jupyter = root / ".venv" / "share" / "jupyter"
    if local_jupyter.is_dir():
        environment["JUPYTER_PATH"] = str(local_jupyter)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=root,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    elapsed = time.perf_counter() - started
    log_path.write_text(completed.stdout, encoding="utf-8")
    print(completed.stdout, end="")
    if completed.returncode != 0:
        raise RuntimeError("nbconvert failed; see {}".format(log_path))

    executed = nbformat.read(str(notebook_path), as_version=4)
    nbformat.validate(executed)
    errors = [
        output
        for cell in executed.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    if errors:
        raise RuntimeError("Executed Notebook contains error outputs.")
    stream_outputs = [
        output
        for cell in executed.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    ]
    if stream_outputs:
        raise RuntimeError("Executed Notebook contains terminal or debug stream outputs.")
    words = count_notebook_markdown_words(notebook_path)
    if words <= 1000:
        raise RuntimeError("Markdown word threshold failed: {}".format(words))
    report = {
        "notebook": NOTEBOOK_FILENAME,
        "command": command,
        "total_execution_seconds": elapsed,
        "success": True,
        "error_output_count": len(errors),
        "stream_output_count": len(stream_outputs),
        "markdown_english_word_count": words,
        "nbconvert_log": str(log_path.relative_to(root)),
    }
    write_json(output_dir / "execution_report.json", report)
    return report
