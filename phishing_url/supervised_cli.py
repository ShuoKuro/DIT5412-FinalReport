from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import RANDOM_SEED
from .supervised_pipeline import run_supervised_pipeline
from .supervised_reporting import print_supervised_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate three classifiers on both fixed feature sets."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--logistic-max-iter", type=int, default=2_000)
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--svm-cache-size", type=float, default=1_024, help="SVM cache in MB.")
    parser.add_argument("--svm-max-iter", type=int, default=-1)
    parser.add_argument("--top-coefficients", type=int, default=15)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_supervised_pipeline(
            project_root=args.project_root,
            random_seed=args.random_seed,
            logistic_max_iter=args.logistic_max_iter,
            svm_c=args.svm_c,
            svm_cache_size=args.svm_cache_size,
            svm_max_iter=args.svm_max_iter,
            top_coefficients=args.top_coefficients,
            progress=True,
        )
    except (FileNotFoundError, ValueError) as error:
        print("錯誤: {}".format(error), file=sys.stderr)
        return 1
    print_supervised_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
