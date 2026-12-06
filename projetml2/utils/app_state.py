"""Cached data access shared by all Streamlit pages."""
from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from src.config import BENCHMARK_PATH, BEST_MODEL_META_PATH, BEST_MODEL_PATH
from src.data_loader import get_train_test_split, load_raw_data
from src.model_selection import DEFAULT_SELECTION_METRIC, DEFAULT_STABILITY_WEIGHT, select_best
from utils.helpers import load_json


@st.cache_data(show_spinner=False)
def raw_data() -> pd.DataFrame:
    return load_raw_data()


@st.cache_data(show_spinner=False)
def split_data():
    return get_train_test_split(raw_data())


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _benchmark(_mt: float) -> dict | None:
    return load_json(BENCHMARK_PATH) if BENCHMARK_PATH.exists() else None


def benchmark() -> dict | None:
    return _benchmark(_mtime(BENCHMARK_PATH))


@st.cache_resource(show_spinner=False)
def _pipeline(path: str, _mt: float):
    return joblib.load(path)


def pipeline(path: str):
    from pathlib import Path

    return _pipeline(path, _mtime(Path(path)))


def best_model():
    if not BEST_MODEL_PATH.exists() or not BEST_MODEL_META_PATH.exists():
        return None, None
    return pipeline(str(BEST_MODEL_PATH)), load_json(BEST_MODEL_META_PATH)


def selection_settings() -> tuple[str, float]:
    return (
        st.session_state.get("selection_metric", DEFAULT_SELECTION_METRIC),
        st.session_state.get("stability_weight", DEFAULT_STABILITY_WEIGHT),
    )


@st.cache_data(show_spinner=False)
def _selection(_mt: float, metric: str, weight: float) -> dict:
    return select_best(benchmark(), metric, weight)


def selection() -> dict | None:
    if benchmark() is None:
        return None
    metric, weight = selection_settings()
    return _selection(_mtime(BENCHMARK_PATH), metric, weight)


def config(bench: dict, config_id: str) -> dict:
    return next(c for c in bench["configurations"] if c["config_id"] == config_id)


def require_benchmark() -> dict:
    bench = benchmark()
    if bench is None:
        st.warning("No benchmark results yet. Open **Model Training Center** and run the benchmark, "
                   "or run `python run_experiments.py`.")
        st.stop()
    return bench
