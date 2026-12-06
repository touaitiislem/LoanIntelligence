"""Exploratory analysis and data-quality profiling (descriptive only – no modelling)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cleaning import iqr_outliers
from src.config import CATEGORICAL_COLS, FLAG_COLS, ID_COL, NUMERIC_COLS, TARGET_COL


def overview(df: pd.DataFrame) -> dict:
    y = df[TARGET_COL]
    return {
        "n_rows": len(df),
        "n_columns": df.shape[1],
        "n_features": len([c for c in df.columns if c not in (ID_COL, TARGET_COL)]),
        "n_numeric": len(NUMERIC_COLS),
        "n_categorical": len(CATEGORICAL_COLS) + len(FLAG_COLS),
        "missing_cells": int(df.isna().sum().sum()),
        "rows_with_missing": int(df.isna().any(axis=1).sum()),
        "missing_pct": float(df.isna().sum().sum() / df.size),
        "duplicates": int(df.drop(columns=[ID_COL]).duplicated().sum()),
        "approval_rate": float((y == "Y").mean()),
        "rejection_rate": float((y == "N").mean()),
    }


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    m = df.isna().sum()
    out = pd.DataFrame({"column": m.index, "missing": m.values, "missing_pct": (m / len(df)).values,
                        "dtype": [str(df[c].dtype) for c in m.index]})
    return out.sort_values("missing", ascending=False).reset_index(drop=True)


def dtype_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        kind = "identifier" if c == ID_COL else "target" if c == TARGET_COL else (
            "numeric" if c in NUMERIC_COLS else "binary flag" if c in FLAG_COLS else "categorical")
        rows.append({"column": c, "stored_dtype": str(df[c].dtype), "semantic_type": kind,
                     "unique_values": int(df[c].nunique(dropna=True))})
    return pd.DataFrame(rows)


def outlier_table(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for c in cols or NUMERIC_COLS:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        mask, lo, hi = iqr_outliers(s)
        rows.append({"column": c, "min": s.min(), "q1": s.quantile(.25), "median": s.median(), "q3": s.quantile(.75),
                     "max": s.max(), "skewness": s.skew(), "iqr_lower": lo, "iqr_upper": hi,
                     "outliers": int(mask.sum()), "outlier_pct": float(mask.mean())})
    return pd.DataFrame(rows)


def approval_by_category(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df.assign(**{col: df[col].astype(object).where(df[col].notna(), "Missing").astype(str)})
    g = d.groupby(col)[TARGET_COL].agg(n="size", approved=lambda s: (s == "Y").sum())
    g["approval_rate"] = g["approved"] / g["n"]
    return g.reset_index().sort_values("n", ascending=False)


def numeric_correlations(df: pd.DataFrame) -> pd.DataFrame:
    d = df[NUMERIC_COLS + FLAG_COLS].apply(pd.to_numeric, errors="coerce").copy()
    d["Approved"] = (df[TARGET_COL] == "Y").astype(int)
    return d.corr()


def data_quality_score(df: pd.DataFrame) -> dict[str, float]:
    """Simple, transparent quality indicators (0–1, higher is better)."""
    completeness = 1 - df.isna().sum().sum() / df.size
    uniqueness = 1 - df.drop(columns=[ID_COL]).duplicated().mean()
    num = df[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    outlier_share = np.mean([iqr_outliers(num[c].dropna())[0].mean() for c in NUMERIC_COLS])
    validity = 1 - outlier_share
    # columns whose stored type does not match their meaning
    mismatches = 0
    if not pd.api.types.is_numeric_dtype(df["Dependents"]):  # a count stored as text because of '3+'
        mismatches += 1
    if pd.api.types.is_float_dtype(df["Credit_History"]):  # a binary flag stored as float
        mismatches += 1
    type_consistency = 1 - mismatches / df.shape[1]
    return {"completeness": float(completeness), "uniqueness": float(uniqueness),
            "outlier_free": float(validity), "type_consistency": float(type_consistency)}
