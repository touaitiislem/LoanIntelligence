"""Evaluation of a fitted pipeline: metrics, curves, cross-validation, bootstrap intervals."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src.config import CV_FOLDS, CV_REPEATS, RANDOM_STATE
from utils.metrics import CV_METRICS


def positive_scores(model, X) -> np.ndarray | None:
    """Score for the 'approved' class in [0, 1] if the model supports predict_proba."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except (AttributeError, NotImplementedError):
            return None
    return None


def compute_metrics(y_true, y_pred, y_score=None) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "false_approval_rate": fp / (fp + tn) if (fp + tn) else np.nan,
        "false_rejection_rate": fn / (fn + tp) if (fn + tp) else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        s = np.clip(np.asarray(y_score, dtype=float), 1e-7, 1 - 1e-7)
        m["roc_auc"] = roc_auc_score(y_true, s)
        m["log_loss"] = log_loss(y_true, s, labels=[0, 1])
        m["brier"] = brier_score_loss(y_true, s)
    else:
        m["roc_auc"] = m["log_loss"] = m["brier"] = np.nan
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in m.items()}


def curves(y_true, y_score) -> dict:
    if y_score is None:
        return {}
    fpr, tpr, thr = roc_curve(y_true, y_score)
    prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=8, strategy="quantile")
    return {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "calibration": {"mean_predicted": prob_pred.tolist(), "fraction_positive": prob_true.tolist()},
    }


def cost_analysis(y_true, y_score, cost_fp: float, cost_fn: float, thresholds=None) -> pd.DataFrame:
    """Expected misclassification cost across decision thresholds (business view)."""
    thresholds = np.linspace(0.05, 0.95, 37) if thresholds is None else thresholds
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = (np.asarray(y_score) >= t).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        rows.append({"threshold": t, "false_approvals": fp, "false_rejections": fn, "total_cost": fp * cost_fp + fn * cost_fn})
    return pd.DataFrame(rows)


def cross_validate_pipeline(pipeline, X, y, folds: int = CV_FOLDS, repeats: int = CV_REPEATS) -> dict:
    """Repeated stratified k-fold CV on the TRAINING data; the whole pipeline is refit per fold."""
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_STATE)
    scoring = {m: m if m != "macro_f1" else "f1_macro" for m in CV_METRICS}
    res = cross_validate(clone(pipeline), X, y, cv=cv, scoring=scoring, n_jobs=1, error_score="raise")
    out = {"folds": folds, "repeats": repeats, "per_fold": {}, "mean": {}, "std": {}}
    for m in CV_METRICS:
        vals = res[f"test_{m}"]
        out["per_fold"][m] = [float(v) for v in vals]
        out["mean"][m] = float(np.mean(vals))
        out["std"][m] = float(np.std(vals, ddof=1))
    out["fit_time_mean"] = float(np.mean(res["fit_time"]))
    return out


def bootstrap_ci(y_true, y_pred, y_score=None, metric: str = "f1", n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of a test-set metric."""
    rng = np.random.default_rng(RANDOM_STATE)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_score = None if y_score is None else np.asarray(y_score)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_metrics(y_true[idx], y_pred[idx], None if y_score is None else y_score[idx])
        vals.append(m[metric])
    vals = np.array([v for v in vals if not np.isnan(v)])
    if len(vals) == 0:
        return (np.nan, np.nan)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
