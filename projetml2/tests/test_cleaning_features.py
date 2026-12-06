import numpy as np
import pandas as pd
import pytest

from src.cleaning import DataCleaner, build_cleaning_report, correct_types
from src.config import PROTECTED_ATTRIBUTES
from src.feature_engineering import FEATURE_GROUPS, CorrelationFilter, FinancialFeatureEngineer
from src.financial_features import compute_financial_features, monthly_installment, rule_based_risk_category


def test_type_correction(raw):
    out = correct_types(raw)
    assert out.loc[raw["Dependents"] == "3+", "Dependents_num"].eq(3).all()
    assert set(out["CreditHistoryStatus"]) == {"Good", "Bad", "Unknown"}
    assert out["CreditHistory_Missing"].sum() == raw["Credit_History"].isna().sum()


def test_cleaner_removes_missing_and_protected(split):
    X_tr, X_te, _, _ = split
    cl = DataCleaner().fit(X_tr)
    out = cl.transform(X_te)
    assert len(out) == len(X_te)  # no test rows dropped
    assert not set(PROTECTED_ATTRIBUTES) & set(out.columns)
    num = out.select_dtypes("number")
    assert num.drop(columns=["Credit_History"]).isna().sum().sum() == 0


def test_cleaner_statistics_come_from_training_data_only(split):
    X_tr, X_te, _, _ = split
    cl = DataCleaner().fit(X_tr)
    poisoned = X_te.copy()
    poisoned["ApplicantIncome"] = 10_000_000
    cl2 = DataCleaner().fit(X_tr)
    assert cl.bounds_ == cl2.bounds_
    # a test value far above the training cap is clipped to the TRAINING bound
    assert cl.transform(poisoned)["ApplicantIncome"].max() == pytest.approx(cl.bounds_["ApplicantIncome"][1])


def test_installment_formula():
    # 100k over 360 months at 0 % = 277.78 per month
    assert monthly_installment(np.array([100.0]), np.array([360.0]), 0.0)[0] == pytest.approx(100000 / 360)
    # standard amortisation: 100k, 12 % p.a., 12 months -> 8884.88
    assert monthly_installment(np.array([100.0]), np.array([12.0]), 0.12)[0] == pytest.approx(8884.88, abs=0.01)


def test_financial_features_do_not_use_target(split):
    X_tr, _, y_tr, _ = split
    Xc = DataCleaner().fit(X_tr).transform(X_tr)
    f1 = compute_financial_features(Xc)
    f2 = compute_financial_features(Xc.assign(Loan_Status="anything"))
    pd.testing.assert_frame_equal(f1, f2)
    assert np.allclose(f1["TotalIncome"], Xc["ApplicantIncome"] + Xc["CoapplicantIncome"])


@pytest.mark.parametrize("groups", [tuple(FEATURE_GROUPS), ("Income",), ("Loan", "Credit risk")])
def test_feature_engineer_group_selection(split, groups):
    X_tr, X_te, _, _ = split
    cl = DataCleaner().fit(X_tr)
    fe = FinancialFeatureEngineer(groups=groups).fit(cl.transform(X_tr))
    out = fe.transform(cl.transform(X_te))
    assert list(out.columns) == list(fe.get_feature_names_out())
    assert not np.isinf(out.select_dtypes("number").to_numpy(dtype=float)).any()


def test_feature_engineer_rejects_unknown_group(split):
    X_tr, *_ = split
    with pytest.raises(ValueError):
        FinancialFeatureEngineer(groups=("Astrology",)).fit(DataCleaner().fit(X_tr).transform(X_tr))


def test_correlation_filter_drops_redundant_and_constant():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = pd.DataFrame({"a": a, "a_copy": a * 2 + 1, "b": rng.normal(size=200), "const": 1.0})
    cf = CorrelationFilter(0.95).fit(X)
    assert cf.selected_ == ["a", "b"]
    assert set(cf.dropped_) == {"a_copy", "const"}


def test_rule_based_risk_tiers():
    ch = pd.Series([1.0, 1.0, 0.0, np.nan, 1.0])
    dti = pd.Series([0.2, 0.35, 0.1, 0.2, 0.5])
    assert rule_based_risk_category(ch, dti).tolist() == ["Low", "Medium", "High", "Medium", "High"]


def test_cleaning_report_has_required_fields(split):
    X_tr, *_ = split
    steps = build_cleaning_report(X_tr)
    assert any(s.name.startswith("Missing values") for s in steps)
    assert all(s.before and s.after and s.transformation and s.reason for s in steps)
