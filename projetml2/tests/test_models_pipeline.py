import numpy as np
import pytest

from src.comparison import improvement_table, leaderboard
from src.evaluation import compute_metrics, cross_validate_pipeline
from src.experiment_tracker import ExperimentTracker
from src.model_selection import rank_configurations, select_best
from src.models import MODEL_KEYS, MODEL_SPECS, build_estimator
from src.preprocessing import build_pipeline
from src.training import train_configuration
from utils.metrics import improvement


@pytest.mark.parametrize("key", MODEL_KEYS)
@pytest.mark.parametrize("version", ["original", "cleaned"])
def test_every_configuration_fits_and_predicts_probabilities(split, key, version):
    X_tr, X_te, y_tr, y_te = split
    pipe = build_pipeline(version, build_estimator(key, {"n_estimators": 50} if key in ("xgboost", "random_forest") else None, y_tr),
                          MODEL_SPECS[key].needs_scaling)
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    assert proba.shape == (len(X_te),) and ((proba >= 0) & (proba <= 1)).all()
    assert compute_metrics(y_te, pipe.predict(X_te), proba)["roc_auc"] > 0.6


def test_unseen_category_and_missing_values_are_handled(split):
    X_tr, X_te, y_tr, _ = split
    for version in ("original", "cleaned"):
        pipe = build_pipeline(version, build_estimator("logistic_regression"), True).fit(X_tr, y_tr)
        row = X_te.head(1).copy()
        row["Property_Area"] = "Lunar colony"
        row["LoanAmount"] = np.nan
        row["Credit_History"] = np.nan
        assert pipe.predict_proba(row).shape == (1, 2)


def test_metrics_confusion_semantics():
    y = np.array([1, 1, 0, 0])
    p = np.array([1, 0, 1, 0])
    m = compute_metrics(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["false_approval_rate"] == 0.5 and m["false_rejection_rate"] == 0.5


def test_improvement_sign_convention():
    assert improvement(0.8, 0.7, "f1") == pytest.approx(0.1)
    assert improvement(0.4, 0.5, "log_loss") == pytest.approx(0.1)  # lower loss = improvement


def test_cross_validation_returns_all_folds(split):
    X_tr, _, y_tr, _ = split
    pipe = build_pipeline("cleaned", build_estimator("logistic_regression"), True)
    cv = cross_validate_pipeline(pipe, X_tr, y_tr, folds=3, repeats=1)
    assert len(cv["per_fold"]["macro_f1"]) == 3
    assert 0 < cv["mean"]["roc_auc"] <= 1


@pytest.fixture(scope="module")
def mini_bench(split):
    X_tr, X_te, y_tr, y_te = split
    configs = []
    for v in ("original", "cleaned"):
        for k in ("logistic_regression", "passive_aggressive"):
            _, rec = train_configuration(k, v, X_tr, y_tr, X_te, y_te, cv_folds=3, cv_repeats=1, explain=True)
            rec["model_path"] = ""
            configs.append(rec)
    return {"run_id": "test", "configurations": configs, "baselines": []}


def test_selection_uses_cv_and_explains(mini_bench):
    sel = select_best(mini_bench, "macro_f1", 0.5)
    ranked = rank_configurations(mini_bench, "macro_f1", 0.5)
    assert sel["best"]["config_id"] == ranked.iloc[0]["config_id"]
    assert ranked["selection_score"].is_monotonic_decreasing
    assert sel["reasons"] and sel["best_before"]["dataset"] == "original" and sel["best_after"]["dataset"] == "cleaned"


def test_leaderboard_and_improvement_table(mini_bench):
    lb = leaderboard(mini_bench)
    assert len(lb) == 4
    imp = improvement_table(mini_bench, ["macro_f1"], "cv")
    assert set(imp["algorithm"]) == {"logistic_regression", "passive_aggressive"}


def test_explanations_present(mini_bench):
    for c in mini_bench["configurations"]:
        assert c["native_importance"], c["config_id"]
        assert c["shap_importance"], c["config_id"]


def test_experiment_tracker_roundtrip(tmp_path):
    tr = ExperimentTracker(tmp_path / "exp.db")
    run = tr.new_run_id("test")
    eid = tr.log(run, "test", "xgboost", "cleaned", {"max_depth": 3}, {"f1": 0.8}, {"mean": {"f1": 0.7}, "std": {"f1": 0.05}}, 0.1)
    df = tr.flat_frame()
    assert df.loc[0, "experiment_id"] == eid and df.loc[0, "test_f1"] == 0.8 and df.loc[0, "cv_f1"] == 0.7
    assert tr.delete_run(run) == 1
