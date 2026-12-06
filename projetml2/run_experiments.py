"""Command-line entry point: run the 8-configuration benchmark and select the best model.

Usage:  python run_experiments.py [--metric macro_f1] [--stability 0.5]
"""
from __future__ import annotations

import argparse

from src.model_selection import save_best_model, select_best
from src.training import run_benchmark
from utils.helpers import fmt_num, get_logger
from utils.metrics import SELECTION_METRICS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", default="macro_f1", choices=SELECTION_METRICS)
    parser.add_argument("--stability", type=float, default=0.5, help="λ penalty on CV standard deviation")
    args = parser.parse_args()
    log = get_logger("run")

    bench = run_benchmark()
    sel = select_best(bench, args.metric, args.stability)
    meta = save_best_model(bench, sel)
    log.info("BEST MODEL: %s on %s data", meta["algorithm_name"], meta["dataset_version"])
    for r in sel["reasons"]:
        log.info("  - %s", r)
    cols = ["model", "dataset", f"cv_{args.metric}", f"cv_{args.metric}_std", "selection_score", "f1", "roc_auc"]
    print(sel["ranking"][cols].to_string(index=False, float_format=lambda v: fmt_num(v)))


if __name__ == "__main__":
    main()
