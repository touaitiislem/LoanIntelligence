"""Global and local explanations: native importances, coefficients and SHAP."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import CATEGORICAL_COLS
from src.feature_engineering import BASE_CATEGORICAL, ENGINEERED_CATEGORICAL

_ALL_CATEGORICAL = sorted(
    set(CATEGORICAL_COLS + BASE_CATEGORICAL + [c for v in ENGINEERED_CATEGORICAL.values() for c in v]),
    key=len,
    reverse=True,
)


def base_feature(name: str) -> str:
    """Map a one-hot column ('Property_Area_Semiurban') back to its source feature."""
    for c in _ALL_CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


def split_pipeline(pipe: Pipeline):
    return pipe[:-1], pipe[-1]


def transformed(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    pre, _ = split_pipeline(pipe)
    return pre.transform(X)


def linear_coefficients(model) -> tuple[np.ndarray, float] | None:
    """Coefficients for LR or calibrated Passive-Aggressive (averaged over calibration folds)."""
    if isinstance(model, LogisticRegression):
        return model.coef_[0], float(model.intercept_[0])
    if isinstance(model, CalibratedClassifierCV):
        ests = [cc.estimator for cc in model.calibrated_classifiers_]
        if all(hasattr(e, "coef_") for e in ests):
            coef = np.mean([e.coef_[0] for e in ests], axis=0)
            intercept = float(np.mean([np.ravel(e.intercept_)[0] for e in ests]))
            return coef, intercept
    return None


def native_importance(pipe: Pipeline, feature_names: list[str]) -> pd.DataFrame:
    """Model-native global importance: tree importances or linear coefficients."""
    model = pipe[-1]
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        kind = "gain importance" if model.__class__.__name__.startswith("XGB") else "impurity importance"
        df = pd.DataFrame({"feature": feature_names, "importance": imp, "signed": imp})
    else:
        lc = linear_coefficients(model)
        if lc is None:
            return pd.DataFrame(columns=["feature", "importance", "signed", "kind"])
        coef, _ = lc
        kind = "coefficient (log-odds per std. unit)" if isinstance(model, LogisticRegression) else "coefficient (margin per std. unit)"
        df = pd.DataFrame({"feature": feature_names, "importance": np.abs(coef), "signed": coef})
    df["kind"] = kind
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def _shap_explainer(model, background: pd.DataFrame):
    import shap

    if model.__class__.__name__ in ("XGBClassifier", "RandomForestClassifier"):
        return shap.TreeExplainer(model), "tree"
    lc = linear_coefficients(model)
    if lc is not None:
        coef, intercept = lc
        return shap.LinearExplainer((coef, intercept), background.values), "linear"
    return None, None


def shap_values(pipe: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """SHAP values (in the model's margin / log-odds space) for the approval class."""
    Xt = transformed(pipe, X)
    bg = Xt if background is None else transformed(pipe, background)
    model = pipe[-1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer, kind = _shap_explainer(model, bg)
            if explainer is None:
                return None
            vals = explainer.shap_values(Xt.values if kind == "linear" else Xt)
    except Exception:  # SHAP is an optional enhancement; never break the app
        return None
    vals = np.asarray(vals)
    if isinstance(vals, list):
        vals = np.asarray(vals[1])
    if vals.ndim == 3:  # (n, features, classes)
        vals = vals[:, :, 1]
    return pd.DataFrame(vals, columns=Xt.columns, index=X.index)


def global_shap_importance(pipe: Pipeline, X: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame:
    sv = shap_values(pipe, X, background)
    if sv is None:
        return pd.DataFrame(columns=["feature", "mean_abs_shap", "mean_shap"])
    out = pd.DataFrame({"feature": sv.columns, "mean_abs_shap": sv.abs().mean().values, "mean_shap": sv.mean().values})
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def aggregate_to_source(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Sum contributions of one-hot columns back to their source feature."""
    d = df.copy()
    d["source"] = d["feature"].map(base_feature)
    agg = d.groupby("source", as_index=False)[value_col].sum()
    return agg.sort_values(value_col, key=np.abs, ascending=False).reset_index(drop=True)


def local_explanation(pipe: Pipeline, X_row: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame | None:
    """Per-feature contributions for one application, aggregated to source features.

    Positive contribution pushes toward APPROVAL, negative toward REJECTION.
    """
    sv = shap_values(pipe, X_row, background)
    if sv is None:
        return None
    df = pd.DataFrame({"feature": sv.columns, "contribution": sv.iloc[0].values})
    agg = aggregate_to_source(df, "contribution")
    return agg[agg["contribution"].abs() > 1e-9].reset_index(drop=True)
