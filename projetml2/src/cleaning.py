"""Pipeline B data cleaning.

`DataCleaner` is a scikit-learn transformer: every statistic it uses (medians,
modes, winsorisation bounds) is learned in `fit` on the TRAINING fold only and
then applied unchanged to validation/test rows – no leakage.

`build_cleaning_report` produces the step-by-step before/after audit trail shown
in the Data Cleaning Laboratory. It also runs on the training set only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import CATEGORICAL_COLS, ID_COL, NUMERIC_COLS, PROTECTED_ATTRIBUTES

WINSOR_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]


def correct_types(df: pd.DataFrame) -> pd.DataFrame:
    """Data type correction (stateless).

    * Dependents '3+' -> numeric 3 (ordinal count) in Dependents_num
    * Credit_History stored as float 1.0/0.0 -> categorical label Good/Bad/Unknown
    * Numeric columns forced to float
    """
    out = df.copy()
    for c in NUMERIC_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    dep = out["Dependents"].astype(object).where(out["Dependents"].notna(), np.nan)
    out["Dependents_num"] = pd.to_numeric(
        pd.Series(dep, index=out.index).replace("3+", "3"), errors="coerce"
    ).astype(float)
    ch = pd.to_numeric(out["Credit_History"], errors="coerce")
    out["Credit_History"] = ch.astype(float)
    out["CreditHistory_Missing"] = ch.isna().astype(int)
    out["CreditHistoryStatus"] = np.select([ch == 1, ch == 0], ["Good", "Bad"], default="Unknown")
    for c in CATEGORICAL_COLS:
        out[c] = out[c].astype(object).where(out[c].notna(), np.nan)
    return out


class DataCleaner(BaseEstimator, TransformerMixin):
    """Fitted cleaning step for pipeline B.

    Parameters
    ----------
    winsor_quantiles : (low, high) quantiles used to cap extreme values.
    drop_protected : drop protected attributes (Gender, Married) from modelling.
    """

    def __init__(self, winsor_quantiles: tuple[float, float] = (0.01, 0.99), drop_protected: bool = True):
        self.winsor_quantiles = winsor_quantiles
        self.drop_protected = drop_protected

    def fit(self, X: pd.DataFrame, y=None):
        Xc = correct_types(X)
        self.modes_ = {c: Xc[c].mode(dropna=True).iloc[0] for c in CATEGORICAL_COLS}
        self.term_mode_ = float(Xc["Loan_Amount_Term"].mode(dropna=True).iloc[0])
        self.dependents_mode_ = float(Xc["Dependents_num"].mode(dropna=True).iloc[0])
        # LoanAmount: median within Education x Self_Employed groups (domain-aware), global fallback
        tmp = Xc.assign(
            Education=Xc["Education"].fillna(self.modes_["Education"]),
            Self_Employed=Xc["Self_Employed"].fillna(self.modes_["Self_Employed"]),
        )
        self.loan_group_median_ = tmp.groupby(["Education", "Self_Employed"])["LoanAmount"].median().to_dict()
        self.loan_median_ = float(Xc["LoanAmount"].median())
        lo, hi = self.winsor_quantiles
        self.bounds_ = {c: (float(Xc[c].quantile(lo)), float(Xc[c].quantile(hi))) for c in WINSOR_COLS}
        self.feature_names_out_ = np.array(list(self._transform(X.head(5)).columns), dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._transform(X)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xc = correct_types(X)
        for c in CATEGORICAL_COLS:
            Xc[c] = Xc[c].fillna(self.modes_[c])
        Xc["Dependents_num"] = Xc["Dependents_num"].fillna(self.dependents_mode_)
        Xc["Loan_Amount_Term"] = Xc["Loan_Amount_Term"].fillna(self.term_mode_)
        Xc["LoanAmount_Missing"] = Xc["LoanAmount"].isna().astype(int)
        keys = list(zip(Xc["Education"], Xc["Self_Employed"]))
        fill = pd.Series([self.loan_group_median_.get(k, self.loan_median_) for k in keys], index=Xc.index)
        Xc["LoanAmount"] = Xc["LoanAmount"].fillna(fill)
        for c, (lo, hi) in self.bounds_.items():
            Xc[c] = Xc[c].clip(lo, hi)
        # Credit_History: keep NaN as explicit 'Unknown' category (informative missingness);
        # numeric copy uses 0.5 = neutral, used only inside engineered interactions.
        drop = [ID_COL] + (PROTECTED_ATTRIBUTES if self.drop_protected else [])
        return Xc.drop(columns=[c for c in drop if c in Xc.columns])


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate applications (ignoring Loan_ID). Applied to TRAINING data only."""
    subset = [c for c in df.columns if c != ID_COL]
    before = len(df)
    out = df.drop_duplicates(subset=subset)
    return out, before - len(out)


def iqr_outliers(s: pd.Series, k: float = 1.5) -> tuple[pd.Series, float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return (s < lo) | (s > hi), lo, hi


# --------------------------------------------------------------------------- audit report
@dataclass
class CleaningStep:
    name: str
    reason: str
    before: str
    transformation: str
    after: str
    affected: int
    unit: str = "rows"
    details: dict = field(default_factory=dict)


def build_cleaning_report(train_df: pd.DataFrame, cleaner: DataCleaner | None = None) -> list[CleaningStep]:
    """Re-run each cleaning operation on the training set and record before/after states."""
    steps: list[CleaningStep] = []
    X = train_df.copy()
    cleaner = cleaner or DataCleaner().fit(X)

    # 1. duplicates
    _, n_dup = remove_duplicates(X)
    steps.append(
        CleaningStep(
            "Duplicate detection",
            "Repeated applications would be over-weighted and could leak between folds.",
            f"{len(X)} rows",
            "Exact duplicates (all columns except Loan_ID) dropped from training data.",
            f"{len(X) - n_dup} rows",
            n_dup,
        )
    )

    # 2. type correction
    n_dep3 = int((X["Dependents"] == "3+").sum())
    steps.append(
        CleaningStep(
            "Data type correction",
            "'3+' is text in a count column; Credit_History is a flag stored as float.",
            "Dependents: text ('0','1','2','3+'); Credit_History: float 1.0/0.0/NaN",
            "Dependents → numeric (3+ → 3); Credit_History → Good/Bad/Unknown category + missing flag.",
            "Dependents_num: float; CreditHistoryStatus: category",
            n_dep3,
            details={"rows with '3+'": n_dep3},
        )
    )

    # 3. missing values per column
    Xt = correct_types(X)
    miss = Xt[CATEGORICAL_COLS + NUMERIC_COLS + ["Credit_History"]].isna().sum()
    strategies = {
        "Gender": f"mode ('{cleaner.modes_['Gender']}') – then excluded from modelling (protected)",
        "Married": f"mode ('{cleaner.modes_['Married']}') – then excluded from modelling (protected)",
        "Dependents": f"mode ({cleaner.modes_['Dependents']})",
        "Self_Employed": f"mode ('{cleaner.modes_['Self_Employed']}')",
        "LoanAmount": "median within Education × Self_Employed group + missing-indicator",
        "Loan_Amount_Term": f"mode ({cleaner.term_mode_:.0f} months)",
        "Credit_History": "kept as explicit 'Unknown' category (missingness is informative)",
    }
    for col, n in miss.items():
        if n == 0:
            continue
        steps.append(
            CleaningStep(
                f"Missing values – {col}",
                "Models cannot use NaN directly; the strategy is chosen per column and learned on training data.",
                f"{n} missing ({n / len(X):.1%})",
                strategies.get(col, "median / mode"),
                "0 missing",
                int(n),
            )
        )

    # 4. outliers
    for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
        s = Xt[c].dropna()
        mask, lo, hi = iqr_outliers(s)
        cap_lo, cap_hi = cleaner.bounds_[c]
        capped = int(((s < cap_lo) | (s > cap_hi)).sum())
        steps.append(
            CleaningStep(
                f"Outliers – {c}",
                "Extreme incomes/amounts are legitimate but dominate distance- and gradient-based models.",
                f"{int(mask.sum())} IQR outliers (outside [{lo:,.0f}, {hi:,.0f}]); max = {s.max():,.0f}",
                f"Winsorised to training 1st–99th percentile [{cap_lo:,.0f}, {cap_hi:,.0f}] + log transform in features. Rows are kept.",
                f"max = {min(s.max(), cap_hi):,.0f}",
                capped,
                details={"iqr_outliers": int(mask.sum())},
            )
        )

    # 5. irrelevant / protected feature removal
    removed = [ID_COL] + (PROTECTED_ATTRIBUTES if cleaner.drop_protected else [])
    steps.append(
        CleaningStep(
            "Irrelevant & protected feature removal",
            "Loan_ID is an identifier. Gender and marital status are protected characteristics in credit regulation; "
            "they are excluded from the cleaned model and used only for the fairness audit.",
            f"{X.shape[1]} input columns",
            f"Removed: {', '.join(removed)}",
            f"{X.shape[1] - len(removed)} input columns",
            len(removed),
            unit="columns",
        )
    )
    return steps
