from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import RANDOM_SEED, SAMPLE_SIZE, TEST_SIZE
from .pipeline import run_pipeline
from .reporting import print_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit a local PhiUSIIL CSV/ZIP, classify features, and create a fixed "
            "stratified sample and train/test split. No web requests are made."
        )
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project directory containing the optional data/ folder (default: current directory).",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Explicit local CSV/ZIP path; relative paths resolve from --project-root.",
    )
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run_pipeline(
            project_root=args.project_root,
            data_path=args.data_path,
            sample_size=args.sample_size,
            test_size=args.test_size,
            random_seed=args.random_seed,
        )
    except (FileNotFoundError, ValueError) as error:
        print("錯誤: {}".format(error), file=sys.stderr)
        return 1
    print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
