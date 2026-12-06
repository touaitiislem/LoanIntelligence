"""Before/after comparison tables built from a benchmark result."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import MODEL_SPECS
from utils.metrics import CV_METRICS, improvement

TABLE_METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc",
                 "log_loss", "brier", "false_approval_rate", "false_rejection_rate", "train_time"]


def leaderboard(bench: dict) -> pd.DataFrame:
    rows = []
    for c in bench["configurations"]:
        r = {"config_id": c["config_id"], "algorithm": c["algorithm"], "model": c["algorithm_name"],
             "dataset": c["dataset_version"], "n_features": c["n_features_model"]}
        r.update({m: c["metrics"].get(m, np.nan) for m in TABLE_METRICS + ["tn", "fp", "fn", "tp"]})
        if c.get("cv"):
            for m in CV_METRICS:
                r[f"cv_{m}"] = c["cv"]["mean"][m]
                r[f"cv_{m}_std"] = c["cv"]["std"][m]
        rows.append(r)
    return pd.DataFrame(rows)


def improvement_table(bench: dict, metrics: list[str] | None = None, source: str = "test") -> pd.DataFrame:
    """After − before per algorithm (sign flipped for error metrics so + = improvement)."""
    metrics = metrics or ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc", "log_loss", "false_approval_rate"]
    lb = leaderboard(bench)
    rows = []
    for algo in lb["algorithm"].unique():
        a = lb[(lb.algorithm == algo) & (lb.dataset == "original")]
        b = lb[(lb.algorithm == algo) & (lb.dataset == "cleaned")]
        if a.empty or b.empty:
            continue
        r = {"algorithm": algo, "model": MODEL_SPECS[algo].name}
        for m in metrics:
            col = m if source == "test" else f"cv_{m}"
            if col not in lb:
                continue
            before, after = float(a[col].iloc[0]), float(b[col].iloc[0])
            r[f"{m}_before"], r[f"{m}_after"] = before, after
            r[f"{m}_improvement"] = improvement(after, before, m)
        rows.append(r)
    return pd.DataFrame(rows)


def paired_cv_differences(bench: dict, metric: str = "macro_f1") -> pd.DataFrame:
    """Fold-by-fold (cleaned − original) differences. Folds are identical across pipelines,
    so paired differences remove fold-difficulty noise."""
    by = {(c["algorithm"], c["dataset_version"]): c for c in bench["configurations"] if c.get("cv")}
    rows = []
    for algo in {k[0] for k in by}:
        if (algo, "original") not in by or (algo, "cleaned") not in by:
            continue
        a = np.array(by[(algo, "original")]["cv"]["per_fold"][metric])
        b = np.array(by[(algo, "cleaned")]["cv"]["per_fold"][metric])
        d = b - a
        rows.append({
            "algorithm": algo, "model": MODEL_SPECS[algo].name, "mean_diff": d.mean(),
            "std_diff": d.std(ddof=1), "folds_improved": int((d > 0).sum()), "n_folds": len(d),
            # Nadeau–Bengio corrected t statistic for repeated k-fold CV (test/train ratio ≈ 1/(k-1))
            "corrected_t": _corrected_t(d, bench),
        })
    return pd.DataFrame(rows).sort_values("mean_diff", ascending=False).reset_index(drop=True)


def _corrected_t(d: np.ndarray, bench: dict) -> float:
    k = bench["configurations"][0]["cv"]["folds"]
    n = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan")
    ratio = 1 / (k - 1)
    return float(d.mean() / np.sqrt((1 / n + ratio) * var))
