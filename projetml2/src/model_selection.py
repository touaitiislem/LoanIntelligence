"""Automatic, transparent model selection across the eight configurations.

Selection uses CROSS-VALIDATION on the training split, not the test set:
the 123-row test set is reserved for the final unbiased report. The selection
score penalises unstable models:

    score = CV mean(metric) − λ · CV std(metric)
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from src.comparison import improvement_table, leaderboard
from src.config import BEST_MODEL_META_PATH, BEST_MODEL_PATH, DATASET_LABELS
from src.models import MODEL_SPECS
from utils.helpers import fmt_num, save_json
from utils.metrics import label

DEFAULT_SELECTION_METRIC = "macro_f1"
DEFAULT_STABILITY_WEIGHT = 0.5


def rank_configurations(bench: dict, metric: str = DEFAULT_SELECTION_METRIC,
                        stability_weight: float = DEFAULT_STABILITY_WEIGHT) -> pd.DataFrame:
    lb = leaderboard(bench)
    if f"cv_{metric}" not in lb:
        raise ValueError(f"Metric '{metric}' has no cross-validation results.")
    lb["selection_score"] = lb[f"cv_{metric}"] - stability_weight * lb[f"cv_{metric}_std"]
    # tie-breakers: higher score, then faster training
    lb = lb.sort_values(["selection_score", "train_time"], ascending=[False, True]).reset_index(drop=True)
    lb["rank"] = np.arange(1, len(lb) + 1)
    return lb


def select_best(bench: dict, metric: str = DEFAULT_SELECTION_METRIC,
                stability_weight: float = DEFAULT_STABILITY_WEIGHT) -> dict:
    ranked = rank_configurations(bench, metric, stability_weight)
    best = ranked.iloc[0]
    second = ranked.iloc[1] if len(ranked) > 1 else None

    def best_of(version: str) -> dict | None:
        sub = ranked[ranked.dataset == version]
        return None if sub.empty else sub.iloc[0].to_dict()

    imp = improvement_table(bench, [metric], source="cv")
    most_improved = None
    if not imp.empty:
        r = imp.sort_values(f"{metric}_improvement", ascending=False).iloc[0]
        most_improved = {"algorithm": r["algorithm"], "model": r["model"], "improvement": float(r[f"{metric}_improvement"])}

    # efficiency: fastest config whose score is within 0.02 of the best
    near = ranked[ranked.selection_score >= best.selection_score - 0.02]
    efficient = near.sort_values("train_time").iloc[0]

    reasons = [
        f"Highest stability-adjusted cross-validated {label(metric)}: "
        f"{fmt_num(best[f'cv_{metric}'])} ± {fmt_num(best[f'cv_{metric}_std'])} "
        f"(score {fmt_num(best.selection_score)} with λ = {stability_weight}).",
        f"Selection uses {bench['configurations'][0]['cv']['folds']}-fold × {bench['configurations'][0]['cv']['repeats']} "
        "repeated cross-validation on the training split – the test set is never used to choose the model.",
        f"Held-out test: {label(metric)} {fmt_num(best[metric])}, ROC-AUC {fmt_num(best['roc_auc'])}, "
        f"false approval rate {fmt_num(best['false_approval_rate'])}, false rejection rate {fmt_num(best['false_rejection_rate'])}.",
    ]
    if second is not None:
        gap = best.selection_score - second.selection_score
        reasons.append(
            f"Runner-up: {second.model} ({DATASET_LABELS[second.dataset]}) at {fmt_num(second.selection_score)} – "
            f"a gap of {gap:.3f}. "
            + ("This gap is smaller than one CV standard deviation, so the two are statistically close."
               if gap < best[f"cv_{metric}_std"] else "The gap exceeds one CV standard deviation.")
        )
    return {
        "metric": metric,
        "stability_weight": stability_weight,
        "best": best.to_dict(),
        "best_before": best_of("original"),
        "best_after": best_of("cleaned"),
        "most_improved": most_improved,
        "most_efficient": efficient.to_dict(),
        "reasons": reasons,
        "ranking": ranked,
    }


def save_best_model(bench: dict, selection: dict) -> dict:
    """Copy the winning pipeline to models/saved_models/best_model.joblib with metadata."""
    best = selection["best"]
    cfg = next(c for c in bench["configurations"] if c["config_id"] == best["config_id"])
    shutil.copyfile(cfg["model_path"], BEST_MODEL_PATH)
    meta = {
        "config_id": cfg["config_id"],
        "algorithm": cfg["algorithm"],
        "algorithm_name": cfg["algorithm_name"],
        "dataset_version": cfg["dataset_version"],
        "probability_kind": MODEL_SPECS[cfg["algorithm"]].probability_kind,
        "selection_metric": selection["metric"],
        "stability_weight": selection["stability_weight"],
        "reasons": selection["reasons"],
        "test_metrics": cfg["metrics"],
        "cv_mean": cfg["cv"]["mean"],
        "cv_std": cfg["cv"]["std"],
        "hyperparameters": cfg["hyperparameters"],
        "benchmark_run_id": bench["run_id"],
        "model_path": str(BEST_MODEL_PATH),
    }
    save_json(meta, BEST_MODEL_META_PATH)
    return meta
