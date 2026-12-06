"""Data loading, schema validation and the single shared train/test partition."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ID_COL,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REQUIRED_COLS,
    SPLIT_PATH,
    TARGET_COL,
    TARGET_POSITIVE,
    TEST_SIZE,
)
from utils.helpers import load_json, save_json


class DataValidationError(ValueError):
    """Raised when a dataset does not match the expected schema."""


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV exactly as published (no transformation besides parsing)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place the CSV in data/raw/.")
    df = pd.read_csv(path)
    validate_schema(df, require_target=True)
    return df


def validate_schema(df: pd.DataFrame, require_target: bool = False) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if require_target and TARGET_COL not in df.columns:
        missing.append(TARGET_COL)
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}")
    if require_target:
        bad = set(df[TARGET_COL].dropna().unique()) - {"Y", "N"}
        if bad:
            raise DataValidationError(f"Unexpected target values: {sorted(bad)}")


def encode_target(y: pd.Series) -> pd.Series:
    """Y -> 1 (approved), N -> 0 (rejected)."""
    return (y == TARGET_POSITIVE).astype(int)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL])
    y = encode_target(df[TARGET_COL])
    return X, y


def get_train_test_split(
    df: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    persist: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the stratified split shared by BOTH pipelines.

    The partition is defined on Loan_IDs and persisted, so every experiment
    (original or cleaned data, any algorithm, any session) uses identical rows.
    """
    df = load_raw_data() if df is None else df
    X, y = split_features_target(df)

    if persist and SPLIT_PATH.exists():
        split = load_json(SPLIT_PATH)
        if split.get("random_state") == random_state and split.get("test_size") == test_size and set(
            split["train_ids"] + split["test_ids"]
        ) == set(df[ID_COL]):
            idx = df.set_index(ID_COL).index
            train_mask = idx.isin(split["train_ids"])
            return X[train_mask], X[~train_mask], y[train_mask], y[~train_mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    if persist:
        save_json(
            {
                "random_state": random_state,
                "test_size": test_size,
                "train_ids": X_train[ID_COL].tolist(),
                "test_ids": X_test[ID_COL].tolist(),
            },
            SPLIT_PATH,
        )
    return X_train, X_test, y_train, y_test


def coerce_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise user-provided application data (form or CSV) to the raw schema dtypes.

    Values are not imputed here – each pipeline handles missing values itself.
    Returns a copy; raises DataValidationError for unusable input.
    """
    validate_schema(df)
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    from src.config import CATEGORICAL_COLS, FLAG_COLS, NUMERIC_COLS

    for c in NUMERIC_COLS + FLAG_COLS:
        converted = pd.to_numeric(out[c], errors="coerce")
        bad = out[c].notna() & converted.isna() & (out[c].astype(str).str.strip() != "")
        if bad.any():
            raise DataValidationError(
                f"Column '{c}' contains non-numeric values in rows {list(np.where(bad)[0][:5] + 1)}"
            )
        if (converted < 0).any():
            raise DataValidationError(f"Column '{c}' contains negative values.")
        out[c] = converted.astype(float)
    if not out["Credit_History"].dropna().isin([0, 1]).all():
        raise DataValidationError("Credit_History must be 0, 1 or empty.")
    for c in CATEGORICAL_COLS:
        s = out[c].astype("string").str.strip()
        s = s.where(s != "", pd.NA)
        if c == "Dependents":
            s = s.str.replace(".0", "", regex=False)
        out[c] = s.astype(object).where(s.notna(), np.nan)
    return out
