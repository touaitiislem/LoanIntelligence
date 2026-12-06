"""Training of single configurations and of the full 8-configuration benchmark."""
from __future__ import annotations

import platform
import time
from datetime import datetime
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.config import (
    BENCHMARK_PATH,
    CV_FOLDS,
    CV_REPEATS,
    DATASET_NAME,
    DATASET_SOURCE,
    DATASET_VERSIONS,
    ID_COL,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TEST_SIZE,
)

RUNS_DIR = RESULTS_DIR / "runs"
from src.data_loader import get_train_test_split, load_raw_data
from src.evaluation import bootstrap_ci, compute_metrics, cross_validate_pipeline, curves, positive_scores
from src.experiment_tracker import ExperimentTracker
from src.explainability import global_shap_importance, native_importance, transformed
from src.models import MODEL_KEYS, MODEL_SPECS, build_estimator, default_params
from src.preprocessing import build_pipeline
from utils.helpers import get_logger, save_json

log = get_logger("training")
ProgressFn = Callable[[float, str], None]


def model_path(version: str, key: str, run_id: str | None = None) -> str:
    folder = MODELS_DIR / ("benchmark" if run_id is None else f"custom/{run_id}")
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder / f"{version}__{key}.joblib")


def train_configuration(
    key: str,
    version: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict | None = None,
    cleaned_options: dict | None = None,
    run_cv: bool = True,
    cv_folds: int = CV_FOLDS,
    cv_repeats: int = CV_REPEATS,
    explain: bool = True,
) -> tuple[object, dict]:
    """Fit one (algorithm, dataset version) configuration and evaluate it.

    Returns the fitted pipeline and a JSON-serialisable result record.
    """
    spec = MODEL_SPECS[key]
    params = {**default_params(key), **(params or {})}
    pipe = build_pipeline(version, build_estimator(key, params, y_train), spec.needs_scaling, cleaned_options)

    cv = cross_validate_pipeline(pipe, X_train, y_train, cv_folds, cv_repeats) if run_cv else None

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipe.predict(X_test)
    y_score = positive_scores(pipe, X_test)
    predict_time = time.perf_counter() - t1

    metrics = compute_metrics(y_test, y_pred, y_score)
    metrics["train_time"] = train_time
    metrics["predict_time_ms_per_row"] = 1000 * predict_time / max(len(X_test), 1)
    ci = {m: bootstrap_ci(y_test, y_pred, y_score, m, n_boot=500) for m in ("f1", "macro_f1", "roc_auc")}

    feat_names = list(transformed(pipe, X_test.head(3)).columns)
    record = {
        "config_id": f"{version}__{key}",
        "algorithm": key,
        "algorithm_name": spec.name,
        "dataset_version": version,
        "hyperparameters": params,
        "pipeline_options": cleaned_options or {},
        "probability_kind": spec.probability_kind,
        "metrics": metrics,
        "test_ci95": ci,
        "cv": cv,
        "curves": curves(y_test, y_score),
        "n_features_model": len(feat_names),
        "feature_names": feat_names,
        "test_predictions": {
            "loan_id": X_test[ID_COL].tolist(),
            "y_true": [int(v) for v in y_test],
            "y_pred": [int(v) for v in y_pred],
            "y_score": None if y_score is None else [float(v) for v in y_score],
        },
    }
    if version == "cleaned":
        record["feature_selection_dropped"] = pipe.named_steps["select"].dropped_
    if explain:
        background = X_train.sample(min(100, len(X_train)), random_state=RANDOM_STATE)
        record["native_importance"] = native_importance(pipe, feat_names).head(40).to_dict("records")
        record["shap_importance"] = global_shap_importance(pipe, X_test, background).head(40).to_dict("records")
    return pipe, record


def _baselines(X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> list[dict]:
    """Reference points that any useful model must beat."""
    majority = int(y_train.mode().iloc[0])
    out = [{"name": "Always approve (majority class)", "metrics": compute_metrics(y_test, np.full(len(y_test), majority))}]
    ch = pd.to_numeric(X_test["Credit_History"], errors="coerce").fillna(1)  # missing -> approve (majority)
    out.append({"name": "Rule: approve iff Credit_History = 1", "metrics": compute_metrics(y_test, (ch == 1).astype(int).values)})
    return out


def run_benchmark(
    models: list[str] | None = None,
    versions: list[str] | None = None,
    params: dict[str, dict] | None = None,
    cleaned_options: dict | None = None,
    progress: ProgressFn | None = None,
    run_type: str = "benchmark",
    save: bool = True,
    cv_folds: int = CV_FOLDS,
    cv_repeats: int = CV_REPEATS,
) -> dict:
    """Train every (algorithm x dataset version) configuration on the SAME split and folds."""
    models = models or MODEL_KEYS
    versions = versions or DATASET_VERSIONS
    params = params or {}
    tracker = ExperimentTracker()
    run_id = tracker.new_run_id(run_type)
    df = load_raw_data()
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    log.info("Run %s: %d train / %d test rows, models=%s, versions=%s", run_id, len(X_train), len(X_test), models, versions)

    configs, total, done = [], len(models) * len(versions), 0
    for version in versions:
        for key in models:
            msg = f"Training {MODEL_SPECS[key].name} on {version} data"
            log.info(msg)
            if progress:
                progress(done / total, msg)
            pipe, rec = train_configuration(
                key, version, X_train, y_train, X_test, y_test, params.get(key),
                cleaned_options if version == "cleaned" else None,
                cv_folds=cv_folds, cv_repeats=cv_repeats,
            )
            path = model_path(version, key, None if run_type == "benchmark" else run_id)
            if save:
                joblib.dump(pipe, path)
            rec["model_path"] = path
            rec["experiment_id"] = tracker.log(
                run_id, run_type, key, version, rec["hyperparameters"], rec["metrics"], rec["cv"],
                rec["metrics"]["train_time"], path, rec["pipeline_options"],
            )
            m = rec["metrics"]
            summary = (
                f"{MODEL_SPECS[key].name} / {version}: test F1 {m['f1']:.3f}, macro-F1 {m['macro_f1']:.3f}, "
                f"AUC {m['roc_auc']:.3f} | CV macro-F1 {rec['cv']['mean']['macro_f1']:.3f} "
                f"+/- {rec['cv']['std']['macro_f1']:.3f} | fit {m['train_time']:.2f}s"
            )
            log.info("  -> %s", summary)
            configs.append(rec)
            done += 1
            if progress:
                progress(done / total, "Done: " + summary)
    if progress:
        progress(1.0, "Completed")

    result = {
        "run_id": run_id,
        "run_type": run_type,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "name": DATASET_NAME, "source": DATASET_SOURCE, "n_rows": len(df), "n_train": len(X_train),
            "n_test": len(X_test), "train_approval_rate": float(y_train.mean()), "test_approval_rate": float(y_test.mean()),
        },
        "protocol": {
            "split": f"stratified hold-out, test_size={TEST_SIZE}, random_state={RANDOM_STATE}",
            "cv": f"RepeatedStratifiedKFold({cv_folds} folds x {cv_repeats} repeats) on training split; identical folds for both pipelines",
            "leakage_controls": [
                "Split defined once on Loan_ID and persisted; shared by every configuration",
                "All imputers, caps, bins, scalers, encoders and correlation filters are fitted inside the pipeline on training folds only",
                "Target never used to build features",
                "Test set used once, after model fitting, for reporting",
            ],
        },
        "environment": {
            "python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
        },
        "baselines": _baselines(X_test, y_train, y_test),
        "configurations": configs,
    }
    if save:
        save_json(result, BENCHMARK_PATH if run_type == "benchmark" else RUNS_DIR / f"{run_id}.json")
    return result


if __name__ == "__main__":
    run_benchmark()
