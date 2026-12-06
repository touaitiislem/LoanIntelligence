"""Construction of the two preprocessing pipelines (A = original, B = cleaned + engineered).

Both return unfitted scikit-learn objects; fitting happens inside cross-validation
folds / on the training split only, which is what prevents leakage.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import DataCleaner
from src.config import CATEGORICAL_COLS, DEFAULT_ANNUAL_INTEREST_RATE, FLAG_COLS, NUMERIC_COLS
from src.feature_engineering import (
    FEATURE_GROUPS,
    CorrelationFilter,
    FinancialFeatureEngineer,
)


def _one_hot() -> OneHotEncoder:
    # handle_unknown='ignore' -> unseen categories at prediction time become all-zero rows
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def build_original_preprocessor(scale: bool) -> ColumnTransformer:
    """Pipeline A: minimal NECESSARY preprocessing of the published columns.

    * median imputation (numeric), most-frequent imputation (categorical / flag)
      – required because scikit-learn estimators reject NaN
    * one-hot encoding – required for text categories
    * standard scaling ONLY for models that need it (linear models)
    No feature engineering, no outlier handling, no type correction, all
    original columns (except the identifier) kept.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC_COLS),
            ("flag", SimpleImputer(strategy="most_frequent"), FLAG_COLS),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot())]), CATEGORICAL_COLS),
        ],
        remainder="drop",  # drops Loan_ID
        verbose_feature_names_out=False,
    )
    return ct


def build_cleaned_steps(
    annual_rate: float = DEFAULT_ANNUAL_INTEREST_RATE,
    groups: tuple[str, ...] = tuple(FEATURE_GROUPS),
    drop_protected: bool = True,
    corr_threshold: float = 0.95,
    winsor_quantiles: tuple[float, float] = (0.01, 0.99),
) -> list[tuple[str, object]]:
    """Pipeline B steps: clean → engineer → encode/scale → select."""
    fe = FinancialFeatureEngineer(annual_rate=annual_rate, groups=tuple(groups))
    # Column lists are only known after fitting, so the encoder selects by dtype.
    from sklearn.compose import make_column_selector

    encoder = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                make_column_selector(dtype_include="number"),
            ),
            (
                "cat",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", _one_hot())]),
                make_column_selector(dtype_exclude="number"),
            ),
        ],
        verbose_feature_names_out=False,
    )
    return [
        ("clean", DataCleaner(winsor_quantiles=winsor_quantiles, drop_protected=drop_protected)),
        ("features", fe),
        ("encode", encoder),
        ("select", CorrelationFilter(threshold=corr_threshold)),
    ]


def build_pipeline(version: str, estimator, needs_scaling: bool, cleaned_options: dict | None = None) -> Pipeline:
    if version == "original":
        steps = [("prep", build_original_preprocessor(scale=needs_scaling))]
    elif version == "cleaned":
        steps = build_cleaned_steps(**(cleaned_options or {}))
    else:
        raise ValueError(f"Unknown dataset version '{version}'")
    pipe = Pipeline(steps + [("model", estimator)])
    pipe.set_output(transform="pandas")
    return pipe
