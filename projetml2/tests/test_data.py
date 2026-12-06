import numpy as np
import pandas as pd
import pytest

from src.config import ID_COL, TARGET_COL
from src.data_loader import DataValidationError, coerce_input_frame, get_train_test_split, validate_schema


def test_raw_dataset_matches_published_schema(raw):
    assert raw.shape == (614, 13)
    assert set(raw[TARGET_COL]) == {"Y", "N"}
    assert raw[ID_COL].is_unique


def test_split_is_stratified_disjoint_and_reproducible(raw):
    X_tr, X_te, y_tr, y_te = get_train_test_split(raw, persist=False)
    assert len(X_tr) + len(X_te) == len(raw)
    assert set(X_tr[ID_COL]).isdisjoint(X_te[ID_COL])
    assert abs(y_tr.mean() - y_te.mean()) < 0.02
    X_tr2, *_ = get_train_test_split(raw, persist=False)
    assert X_tr[ID_COL].tolist() == X_tr2[ID_COL].tolist()


def test_target_not_in_features(split):
    X_tr, X_te, _, _ = split
    assert TARGET_COL not in X_tr.columns and TARGET_COL not in X_te.columns


def test_schema_validation_reports_missing_columns(raw):
    with pytest.raises(DataValidationError, match="LoanAmount"):
        validate_schema(raw.drop(columns=["LoanAmount"]))


def test_coerce_rejects_non_numeric_and_negative(raw):
    bad = raw.head(3).copy()
    bad["ApplicantIncome"] = bad["ApplicantIncome"].astype(object)
    bad.loc[bad.index[0], "ApplicantIncome"] = "abc"
    with pytest.raises(DataValidationError, match="non-numeric"):
        coerce_input_frame(bad)
    neg = raw.head(3).copy()
    neg.loc[neg.index[0], "LoanAmount"] = -5
    with pytest.raises(DataValidationError, match="negative"):
        coerce_input_frame(neg)


def test_coerce_accepts_blank_cells(raw):
    d = raw.head(2).astype(object).copy()
    d.loc[d.index[0], "Gender"] = ""
    d.loc[d.index[0], "LoanAmount"] = ""
    out = coerce_input_frame(d)
    assert pd.isna(out.loc[out.index[0], "Gender"]) and np.isnan(out.loc[out.index[0], "LoanAmount"])
