"""Pure, row-wise financial feature functions and their documentation catalogue.

Every feature here is computed ONLY from applicant information available at
application time. None uses the target. Features that need learned parameters
(e.g. quantile bins) are fitted in `feature_engineering.FinancialFeatureEngineer`
on training data only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ANNUAL_INTEREST_RATE,
    HIGH_BURDEN_THRESHOLD,
    LOAN_AMOUNT_UNIT,
    MODERATE_BURDEN_THRESHOLD,
)

EPS = 1e-9


def total_income(df: pd.DataFrame) -> pd.Series:
    return df["ApplicantIncome"].fillna(0) + df["CoapplicantIncome"].fillna(0)


def monthly_installment(
    loan_amount_thousands: pd.Series | np.ndarray,
    term_months: pd.Series | np.ndarray,
    annual_rate: float = DEFAULT_ANNUAL_INTEREST_RATE,
) -> np.ndarray:
    """Standard amortised installment (EMI): P·r·(1+r)^n / ((1+r)^n − 1).

    Uses an ASSUMED annual interest rate (the dataset has none).
    With rate 0 it reduces to P / n.
    """
    p = np.asarray(loan_amount_thousands, dtype=float) * LOAN_AMOUNT_UNIT
    n = np.asarray(term_months, dtype=float)
    n = np.where((n <= 0) | np.isnan(n), np.nan, n)
    r = annual_rate / 12.0
    if r == 0:
        return p / n
    growth = np.power(1 + r, n)
    return p * r * growth / (growth - 1)


def compute_financial_features(df: pd.DataFrame, annual_rate: float = DEFAULT_ANNUAL_INTEREST_RATE) -> pd.DataFrame:
    """Return a DataFrame of deterministic financial features (no learned parameters).

    Expects imputed inputs (LoanAmount, Loan_Amount_Term, Credit_History, Dependents_num).
    """
    out = pd.DataFrame(index=df.index)
    app = df["ApplicantIncome"].astype(float)
    coapp = df["CoapplicantIncome"].astype(float)
    tot = app + coapp
    loan = df["LoanAmount"].astype(float)
    term = df["Loan_Amount_Term"].astype(float)

    # ---- income features
    out["TotalIncome"] = tot
    out["Log_TotalIncome"] = np.log1p(tot)
    out["Log_ApplicantIncome"] = np.log1p(app)
    out["ApplicantIncomeShare"] = np.where(tot > 0, app / (tot + EPS), 0.0)
    out["CoapplicantIncomeShare"] = np.where(tot > 0, coapp / (tot + EPS), 0.0)
    out["HasCoapplicantIncome"] = (coapp > 0).astype(int)

    # ---- loan features
    out["Log_LoanAmount"] = np.log1p(loan)
    out["LoanTermYears"] = term / 12.0
    annual_income = tot * 12.0
    out["LoanToIncome"] = np.where(annual_income > 0, loan * LOAN_AMOUNT_UNIT / (annual_income + EPS), np.nan)
    emi = monthly_installment(loan, term, annual_rate)
    out["MonthlyInstallment"] = emi
    out["Log_MonthlyInstallment"] = np.log1p(emi)

    # ---- credit-risk / affordability features
    out["InstallmentToIncome"] = np.where(tot > 0, emi / (tot + EPS), np.nan)
    out["IncomeToInstallment"] = np.where(emi > 0, tot / (emi + EPS), np.nan)
    out["ResidualIncome"] = tot - emi
    dependents = df["Dependents_num"].astype(float) if "Dependents_num" in df else pd.Series(0.0, index=df.index)
    out["IncomePerHouseholdMember"] = tot / (1.0 + 1.0 + dependents)  # applicant + 1 adult + dependents (approx.)
    out["ResidualIncomePerMember"] = out["ResidualIncome"] / (1.0 + 1.0 + dependents)
    out["HighBurden"] = (out["InstallmentToIncome"] > HIGH_BURDEN_THRESHOLD).astype(int)

    # ---- advanced / interaction features
    ch = df["Credit_History"].astype(float)
    out["CreditHistory_x_Affordability"] = ch.fillna(0.5) * np.log1p(out["IncomeToInstallment"].fillna(0))
    out["LogIncome_x_LogLoan"] = out["Log_TotalIncome"] * out["Log_LoanAmount"]

    # Replace infinities from degenerate rows by NaN (later imputed)
    return out.replace([np.inf, -np.inf], np.nan)


def burden_category(installment_to_income: pd.Series) -> pd.Series:
    """Rule-based affordability band using common underwriting ratio guidance."""
    bins = [-np.inf, MODERATE_BURDEN_THRESHOLD, HIGH_BURDEN_THRESHOLD, np.inf]
    labels = ["Comfortable", "Moderate", "High"]
    return pd.cut(installment_to_income, bins=bins, labels=labels).astype(object).fillna("Unknown")


def term_category(term_months: pd.Series) -> pd.Series:
    bins = [-np.inf, 180, 360 - 1, 360, np.inf]
    labels = ["Short (≤15y)", "Medium (15–30y)", "Standard (30y)", "Long (>30y)"]
    return pd.cut(term_months, bins=bins, labels=labels).astype(object).fillna("Unknown")


def rule_based_risk_category(credit_history: pd.Series, installment_to_income: pd.Series) -> pd.Series:
    """Transparent rule-based risk tier (independent of the ML model and the target).

    * Low      – credit history meets guidelines AND installment ≤ 28 % of income
    * Medium   – credit history meets guidelines AND installment 28–40 %,
                 or credit history unknown with installment ≤ 40 %
    * High     – credit history does NOT meet guidelines, or installment > 40 %
    """
    ch = credit_history.astype(float)
    dti = installment_to_income.astype(float)
    risk = np.full(len(ch), "Medium", dtype=object)
    risk[(ch == 1) & (dti <= MODERATE_BURDEN_THRESHOLD)] = "Low"
    risk[(ch == 0) | (dti > HIGH_BURDEN_THRESHOLD)] = "High"
    return pd.Series(risk, index=credit_history.index)


# --------------------------------------------------------------------------- catalogue
FEATURE_CATALOG: dict[str, dict[str, str]] = {
    "TotalIncome": {
        "group": "Income",
        "meaning": "Household monthly income = applicant + co-applicant income.",
        "why": "Lenders assess repayment capacity at household level; many applicants with low personal income have a co-applicant.",
    },
    "Log_TotalIncome": {
        "group": "Income",
        "meaning": "log(1 + TotalIncome).",
        "why": "Income is heavily right-skewed; the log compresses extreme earners and helps linear models.",
    },
    "Log_ApplicantIncome": {
        "group": "Income",
        "meaning": "log(1 + ApplicantIncome).",
        "why": "Same skew correction for the primary applicant.",
    },
    "ApplicantIncomeShare": {
        "group": "Income",
        "meaning": "Share of household income earned by the applicant.",
        "why": "Captures dependence on a second earner (concentration of income risk).",
    },
    "CoapplicantIncomeShare": {
        "group": "Income",
        "meaning": "Share of household income earned by the co-applicant.",
        "why": "Diversified household income can reduce repayment risk.",
    },
    "HasCoapplicantIncome": {
        "group": "Income",
        "meaning": "1 if the co-applicant declares income.",
        "why": "A second income source acts as a repayment buffer.",
    },
    "IncomeCategory": {
        "group": "Income",
        "meaning": "Low / Middle / High household income tercile (cut-offs learned on training data).",
        "why": "Non-linear income effects become explicit categories for linear models.",
    },
    "Log_LoanAmount": {
        "group": "Loan",
        "meaning": "log(1 + LoanAmount).",
        "why": "Loan amounts are right-skewed with large outliers.",
    },
    "LoanTermYears": {
        "group": "Loan",
        "meaning": "Loan duration in years.",
        "why": "Readable duration; longer terms lower the installment but extend exposure.",
    },
    "TermCategory": {
        "group": "Loan",
        "meaning": "Short / Medium / Standard (30y) / Long term band.",
        "why": "Term values are concentrated on a few standard products – a categorical view is more natural.",
    },
    "LoanToIncome": {
        "group": "Loan",
        "meaning": "Loan principal ÷ annual household income.",
        "why": "Classic leverage measure – how many years of income the loan represents.",
    },
    "MonthlyInstallment": {
        "group": "Loan",
        "meaning": "Estimated monthly installment (amortised, ASSUMED annual rate, default 9 %).",
        "why": "Translates loan size and term into the monthly cash outflow the household must sustain.",
    },
    "Log_MonthlyInstallment": {
        "group": "Loan",
        "meaning": "log(1 + MonthlyInstallment).",
        "why": "Skew correction.",
    },
    "InstallmentToIncome": {
        "group": "Credit risk",
        "meaning": "Installment ÷ monthly household income – a debt-to-income proxy for THIS loan only.",
        "why": "The core affordability ratio used in underwriting (existing debts are not in the dataset).",
    },
    "IncomeToInstallment": {
        "group": "Credit risk",
        "meaning": "Monthly household income ÷ installment (coverage ratio).",
        "why": "How many times income covers the payment; higher = safer.",
    },
    "BurdenCategory": {
        "group": "Credit risk",
        "meaning": "Comfortable (≤28 %) / Moderate (28–40 %) / High (>40 %) installment-to-income band.",
        "why": "Encodes common underwriting thresholds as an interpretable risk flag.",
    },
    "HighBurden": {
        "group": "Credit risk",
        "meaning": "1 if installment-to-income exceeds 40 %.",
        "why": "Loan burden indicator used by the rule-based risk tier.",
    },
    "ResidualIncome": {
        "group": "Credit risk",
        "meaning": "Monthly household income left after the installment.",
        "why": "Financial capacity remaining to cover living costs.",
    },
    "IncomePerHouseholdMember": {
        "group": "Credit risk",
        "meaning": "Household income ÷ (2 adults + dependents) – approximate household size.",
        "why": "Same income supports more people in larger households (financial stability indicator).",
    },
    "ResidualIncomePerMember": {
        "group": "Credit risk",
        "meaning": "Residual income ÷ approximate household size.",
        "why": "Combines affordability and household obligations into one capacity indicator.",
    },
    "CreditHistory_x_Affordability": {
        "group": "Advanced",
        "meaning": "Credit_History × log(1 + income coverage); unknown history counted as 0.5.",
        "why": "Affordability matters mostly when the credit record is acceptable – an explicit interaction for linear models.",
    },
    "LogIncome_x_LogLoan": {
        "group": "Advanced",
        "meaning": "log income × log loan amount.",
        "why": "Interaction between applicant capacity and requested amount.",
    },
    "Credit_Property": {
        "group": "Advanced",
        "meaning": "Combination of credit-history status and property area (e.g. 'Good|Semiurban').",
        "why": "Relevant categorical combination – lets linear models learn area-specific credit effects.",
    },
    "CreditHistory_Missing": {
        "group": "Advanced",
        "meaning": "1 if credit history was not reported.",
        "why": "Missingness itself can be informative; keeping it explicit avoids hiding it with imputation.",
    },
}
