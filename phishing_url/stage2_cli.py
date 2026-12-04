from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from .config import EDA_TOP_FEATURES, KMEANS_N_INIT, RANDOM_SEED, SILHOUETTE_SAMPLE_SIZE
from .stage2_pipeline import run_stage2_pipeline
from .stage2_reporting import print_stage2_result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run train-safe EDA and K-means profiling from fixed step 1 outputs."
    )
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--top-features", type=int, default=EDA_TOP_FEATURES)
    parser.add_argument("--k", type=int, default=None, help="Optional manual k; default uses the documented recommendation rule.")
    parser.add_argument("--random-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--n-init", type=int, default=KMEANS_N_INIT)
    parser.add_argument("--silhouette-sample-size", type=int, default=SILHOUETTE_SAMPLE_SIZE)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_stage2_pipeline(
            project_root=args.project_root,
            top_features=args.top_features,
            selected_k=args.k,
            random_seed=args.random_seed,
            n_init=args.n_init,
            silhouette_sample_size=args.silhouette_sample_size,
        )
    except (FileNotFoundError, ValueError) as error:
        print("錯誤: {}".format(error), file=sys.stderr)
        return 1
    print_stage2_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
