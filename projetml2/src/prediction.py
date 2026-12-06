"""Prediction engine for single applications and CSV batches."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import BEST_MODEL_META_PATH, BEST_MODEL_PATH, ID_COL, MODELS_DIR, REQUIRED_COLS
from src.data_loader import DataValidationError, coerce_input_frame
from src.financial_features import compute_financial_features, rule_based_risk_category
from src.models import MODEL_SPECS, PROBABILITY_LABELS
from utils.helpers import load_json

REVIEW_BAND = (0.35, 0.65)  # scores in this band are routed to mandatory human review
MAX_BATCH_ROWS = 10_000


def load_pipeline(path: Path | str):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run the benchmark first.")
    return joblib.load(path)


def benchmark_model_path(version: str, key: str) -> Path:
    return MODELS_DIR / "benchmark" / f"{version}__{key}.joblib"


def load_best():
    if not BEST_MODEL_PATH.exists() or not BEST_MODEL_META_PATH.exists():
        raise FileNotFoundError("No best model saved yet. Run the benchmark first.")
    return joblib.load(BEST_MODEL_PATH), load_json(BEST_MODEL_META_PATH)


def applicant_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Transparent financial indicators for display (computed from the input, no model)."""
    d = df.copy()
    d["LoanAmount"] = d["LoanAmount"].astype(float)
    d["Loan_Amount_Term"] = d["Loan_Amount_Term"].astype(float).fillna(360.0)
    d["Dependents_num"] = pd.to_numeric(d["Dependents"].replace("3+", "3"), errors="coerce").fillna(0)
    f = compute_financial_features(d)
    out = f[["TotalIncome", "LoanToIncome", "MonthlyInstallment", "InstallmentToIncome", "ResidualIncome"]].copy()
    out["RuleRiskTier"] = rule_based_risk_category(d["Credit_History"], f["InstallmentToIncome"])
    out.loc[d["LoanAmount"].isna(), ["LoanToIncome", "MonthlyInstallment", "InstallmentToIncome", "ResidualIncome"]] = np.nan
    out.loc[d["LoanAmount"].isna(), "RuleRiskTier"] = "Unknown (no loan amount)"
    return out


def predict_frame(pipeline, df: pd.DataFrame, algorithm: str, threshold: float = 0.5) -> pd.DataFrame:
    """Predict a frame of raw applications. Returns one row per application."""
    X = coerce_input_frame(df)
    if ID_COL not in X:
        X[ID_COL] = [f"APP-{i + 1:05d}" for i in range(len(X))]
    spec = MODEL_SPECS[algorithm]
    scores = pipeline.predict_proba(X)[:, 1] if hasattr(pipeline, "predict_proba") else None
    preds = (scores >= threshold).astype(int) if scores is not None else pipeline.predict(X)
    out = pd.DataFrame({ID_COL: X[ID_COL].values})
    out["prediction"] = np.where(preds == 1, "Approved", "Rejected")
    if scores is not None:
        out["approval_score"] = np.round(scores, 4)
        out["rejection_score"] = np.round(1 - scores, 4)
        out["score_type"] = spec.probability_kind
        out["human_review"] = np.where(
            (scores >= REVIEW_BAND[0]) & (scores <= REVIEW_BAND[1]), "Required – borderline score", "Recommended"
        )
    ind = applicant_indicators(X).reset_index(drop=True)
    out = pd.concat([out, ind[["RuleRiskTier", "InstallmentToIncome", "LoanToIncome"]].round(4)], axis=1)
    hi_risk_approved = (out["prediction"] == "Approved") & (out["RuleRiskTier"] == "High")
    if "human_review" in out:
        out.loc[hi_risk_approved, "human_review"] = "Required – approval despite high rule-based risk"
    out["model"] = spec.name
    return out


def validate_batch(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems (empty = valid)."""
    problems = []
    if df.empty:
        return ["The file contains no rows."]
    if len(df) > MAX_BATCH_ROWS:
        problems.append(f"Too many rows ({len(df)}); maximum is {MAX_BATCH_ROWS}.")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        problems.append("Missing required columns: " + ", ".join(missing))
        return problems
    try:
        coerce_input_frame(df)
    except DataValidationError as e:
        problems.append(str(e))
    from src.config import ALLOWED_CATEGORIES

    for col, allowed in ALLOWED_CATEGORIES.items():
        vals = set(df[col].dropna().astype(str).str.strip()) - set(allowed) - {""}
        vals = {v for v in vals if not (col == "Dependents" and v.replace(".0", "") in allowed)}
        if vals:
            problems.append(f"Warning – unseen categories in '{col}': {sorted(vals)[:5]} (encoded as 'unknown').")
    return problems


def probability_label(algorithm: str) -> str:
    return PROBABILITY_LABELS[MODEL_SPECS[algorithm].probability_kind]
