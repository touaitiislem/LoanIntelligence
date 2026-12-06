"""Metric metadata shared by evaluation, comparison, selection and the UI."""
from __future__ import annotations

# name -> (label, higher_is_better, description)
METRICS: dict[str, tuple[str, bool, str]] = {
    "accuracy": ("Accuracy", True, "Share of correct decisions. Misleading under class imbalance (69 % approvals)."),
    "precision": ("Precision (approve)", True, "Of the applications predicted APPROVED, the share that were truly approved. Low precision = many false approvals."),
    "recall": ("Recall (approve)", True, "Of the truly approved applications, the share the model approves. Low recall = many false rejections."),
    "f1": ("F1 (approve)", True, "Harmonic mean of precision and recall for the approval class."),
    "macro_f1": ("Macro F1", True, "Unweighted mean of the F1 of both classes – rewards getting rejections right too."),
    "balanced_accuracy": ("Balanced accuracy", True, "Mean of recall on approvals and on rejections."),
    "specificity": ("Specificity (reject)", True, "Share of truly rejected applications the model rejects."),
    "roc_auc": ("ROC-AUC", True, "Probability that a random approved case is scored above a random rejected case."),
    "log_loss": ("Log loss", False, "Penalty for confident wrong probabilities (lower is better)."),
    "brier": ("Brier score", False, "Mean squared error of the probability/score (lower is better)."),
    "false_approval_rate": ("False approval rate", False, "FP / (FP + TN): share of applications that should be rejected but are approved – credit-loss risk."),
    "false_rejection_rate": ("False rejection rate", False, "FN / (FN + TP): share of creditworthy applicants wrongly rejected – lost business, customer harm."),
    "train_time": ("Training time (s)", False, "Wall-clock fit time of the full pipeline on the training split."),
}

SELECTION_METRICS = ["f1", "macro_f1", "roc_auc", "balanced_accuracy", "recall", "precision", "accuracy"]
CV_METRICS = ["accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc"]


def label(metric: str) -> str:
    return METRICS.get(metric, (metric, True, ""))[0]


def higher_is_better(metric: str) -> bool:
    return METRICS.get(metric, (metric, True, ""))[1]


def improvement(after: float, before: float, metric: str) -> float:
    """Signed improvement: positive always means 'cleaning helped'."""
    diff = after - before
    return diff if higher_is_better(metric) else -diff
