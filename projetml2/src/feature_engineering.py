"""Fitted feature-engineering and feature-selection transformers for pipeline B."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import DEFAULT_ANNUAL_INTEREST_RATE
from src.financial_features import (
    FEATURE_CATALOG,
    burden_category,
    compute_financial_features,
    term_category,
)

FEATURE_GROUPS = ["Income", "Loan", "Credit risk", "Advanced"]

# Numeric features handed to the model, by group (order = preference when the
# correlation filter must drop one of two redundant features).
ENGINEERED_NUMERIC: dict[str, list[str]] = {
    "Income": ["Log_TotalIncome", "Log_ApplicantIncome", "ApplicantIncomeShare", "HasCoapplicantIncome"],
    "Loan": ["Log_LoanAmount", "LoanTermYears", "LoanToIncome", "Log_MonthlyInstallment"],
    "Credit risk": [
        "InstallmentToIncome",
        "IncomeToInstallment",
        "ResidualIncome",
        "IncomePerHouseholdMember",
        "ResidualIncomePerMember",
        "HighBurden",
    ],
    "Advanced": ["CreditHistory_x_Affordability", "LogIncome_x_LogLoan", "CreditHistory_Missing"],
}
ENGINEERED_CATEGORICAL: dict[str, list[str]] = {
    "Income": ["IncomeCategory"],
    "Loan": ["TermCategory"],
    "Credit risk": ["BurdenCategory"],
    "Advanced": ["Credit_Property"],
}
# Cleaned base columns always kept in pipeline B
BASE_NUMERIC = ["Dependents_num", "LoanAmount_Missing"]
BASE_CATEGORICAL = ["Education", "Self_Employed", "Property_Area", "CreditHistoryStatus"]
# When no engineered "Income"/"Loan" group is selected, fall back to the cleaned raw values
RAW_FALLBACK = {"Income": ["ApplicantIncome", "CoapplicantIncome"], "Loan": ["LoanAmount", "Loan_Amount_Term"]}
# Heavy-tailed engineered ratios capped at training quantiles
CLIP_COLS = ["LoanToIncome", "InstallmentToIncome", "IncomeToInstallment", "ResidualIncome",
             "IncomePerHouseholdMember", "ResidualIncomePerMember"]


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Generate financial features from cleaned data.

    Learned on training data only: income tercile cut-offs and the 1st/99th
    percentile caps of heavy-tailed ratios.
    """

    def __init__(
        self,
        annual_rate: float = DEFAULT_ANNUAL_INTEREST_RATE,
        groups: tuple[str, ...] = tuple(FEATURE_GROUPS),
        clip_quantiles: tuple[float, float] = (0.01, 0.99),
    ):
        self.annual_rate = annual_rate
        self.groups = groups
        self.clip_quantiles = clip_quantiles

    def _raw_features(self, X: pd.DataFrame) -> pd.DataFrame:
        f = compute_financial_features(X, self.annual_rate)
        return f

    def fit(self, X: pd.DataFrame, y=None):
        unknown = set(self.groups) - set(FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"Unknown feature groups: {unknown}")
        f = self._raw_features(X)
        self.income_bins_ = [float(v) for v in f["TotalIncome"].quantile([1 / 3, 2 / 3]).values]
        lo, hi = self.clip_quantiles
        self.clip_bounds_ = {c: (float(f[c].quantile(lo)), float(f[c].quantile(hi))) for c in CLIP_COLS}
        self.numeric_features_, self.categorical_features_ = self._selected_columns()
        return self

    def _selected_columns(self) -> tuple[list[str], list[str]]:
        num, cat = list(BASE_NUMERIC), list(BASE_CATEGORICAL)
        for g in FEATURE_GROUPS:
            if g in self.groups:
                num += ENGINEERED_NUMERIC[g]
                cat += ENGINEERED_CATEGORICAL[g]
            else:
                num += RAW_FALLBACK.get(g, [])
        if "Advanced" not in self.groups:
            num.append("CreditHistory_Missing")
        return num, cat

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        f = self._raw_features(X)
        for c, (lo, hi) in self.clip_bounds_.items():
            f[c] = f[c].clip(lo, hi)
        b1, b2 = self.income_bins_
        f["IncomeCategory"] = pd.cut(
            f["TotalIncome"], [-np.inf, b1, b2, np.inf], labels=["Low", "Middle", "High"]
        ).astype(object)
        f["TermCategory"] = term_category(X["Loan_Amount_Term"])
        f["BurdenCategory"] = burden_category(f["InstallmentToIncome"])
        f["Credit_Property"] = X["CreditHistoryStatus"].astype(str) + "|" + X["Property_Area"].astype(str)
        full = pd.concat([X, f.drop(columns=[c for c in f.columns if c in X.columns])], axis=1)
        return full[self.numeric_features_ + self.categorical_features_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.numeric_features_ + self.categorical_features_, dtype=object)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Feature selection: drop constant columns and one of each highly correlated pair.

    Correlations are computed on the training data seen in `fit` only. Of two
    correlated columns the one appearing LATER is dropped, so column order
    expresses preference.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        dropped: dict[str, str] = {}
        std = X.std(numeric_only=True)
        for c in std.index[std.fillna(0) == 0]:
            dropped[str(c)] = "constant in training data"
        keep = [c for c in X.columns if c not in dropped]
        corr = X[keep].corr().abs()
        cols = list(corr.columns)
        for i, a in enumerate(cols):
            if a in dropped:
                continue
            for b in cols[i + 1 :]:
                if b not in dropped and corr.loc[a, b] > self.threshold:
                    dropped[str(b)] = f"|r| = {corr.loc[a, b]:.3f} with {a}"
        self.dropped_ = dropped
        self.selected_ = [c for c in X.columns if c not in dropped]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(X)[self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_, dtype=object)


def describe_engineered_features() -> pd.DataFrame:
    return pd.DataFrame(
        [{"feature": k, **v} for k, v in FEATURE_CATALOG.items()],
        columns=["feature", "group", "meaning", "why"],
    )
