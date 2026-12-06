import numpy as np
import pandas as pd

from src.fairness import disparity_summary, group_metrics
from src.models import build_estimator
from src.prediction import predict_frame, validate_batch
from src.preprocessing import build_pipeline


def _fitted(split):
    X_tr, _, y_tr, _ = split
    return build_pipeline("cleaned", build_estimator("logistic_regression"), True).fit(X_tr, y_tr)


def test_predict_frame_outputs(split):
    _, X_te, _, _ = split
    out = predict_frame(_fitted(split), X_te.head(20), "logistic_regression")
    assert len(out) == 20
    assert set(out.prediction) <= {"Approved", "Rejected"}
    assert out.approval_score.between(0, 1).all()
    assert np.allclose(out.approval_score + out.rejection_score, 1, atol=1e-3)
    assert out.human_review.notna().all()


def test_predict_frame_generates_ids_when_missing(split):
    _, X_te, _, _ = split
    out = predict_frame(_fitted(split), X_te.head(3).drop(columns=["Loan_ID"]), "logistic_regression")
    assert out["Loan_ID"].tolist() == ["APP-00001", "APP-00002", "APP-00003"]


def test_validate_batch_detects_problems(split):
    _, X_te, _, _ = split
    assert validate_batch(X_te.head(5)) == []
    assert any("Missing required columns" in p for p in validate_batch(X_te.drop(columns=["Education"])))
    assert validate_batch(X_te.head(0)) == ["The file contains no rows."]
    weird = X_te.head(3).copy()
    weird["Property_Area"] = "Mars"
    assert any(p.startswith("Warning") for p in validate_batch(weird))
    bad = X_te.head(3).astype(object).copy()
    bad["LoanAmount"] = "lots"
    assert any("non-numeric" in p for p in validate_batch(bad))


def test_group_metrics_and_disparity():
    y = np.array([1, 1, 0, 0] * 10)
    p = np.array([1, 0, 1, 0] * 10)
    g = pd.Series(["A"] * 20 + ["B"] * 20)
    gm = group_metrics(y, p, g)
    assert set(gm.group) == {"A", "B"}
    assert gm.false_approval_rate.tolist() == [0.5, 0.5]
    ds = disparity_summary(gm)
    assert ds["demographic_parity_gap"] == 0


def test_group_metrics_marks_missing_as_unknown():
    gm = group_metrics([1, 0], [1, 0], pd.Series(["A", None]))
    assert "Unknown" in gm.group.tolist()
