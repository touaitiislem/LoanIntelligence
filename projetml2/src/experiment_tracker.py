"""SQLite experiment tracking."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import EXPERIMENT_DB_PATH
from utils.helpers import NumpyEncoder

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id   TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    run_type        TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    algorithm       TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    hyperparameters TEXT NOT NULL,
    pipeline_options TEXT,
    metrics         TEXT NOT NULL,
    cv_results      TEXT,
    train_time      REAL,
    model_path      TEXT,
    notes           TEXT
);
"""


class ExperimentTracker:
    def __init__(self, db_path: Path | str = EXPERIMENT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(SCHEMA)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def new_run_id(prefix: str = "run") -> str:
        return f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"

    def log(
        self,
        run_id: str,
        run_type: str,
        algorithm: str,
        dataset_version: str,
        hyperparameters: dict,
        metrics: dict,
        cv_results: dict | None = None,
        train_time: float | None = None,
        model_path: str | None = None,
        pipeline_options: dict | None = None,
        notes: str = "",
    ) -> str:
        exp_id = f"EXP-{uuid.uuid4().hex[:10].upper()}"
        dump = lambda o: json.dumps(o, cls=NumpyEncoder)  # noqa: E731
        cv_summary = None
        if cv_results:
            cv_summary = {k: cv_results[k] for k in ("mean", "std", "folds", "repeats") if k in cv_results}
        with self._conn() as c:
            c.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    exp_id, run_id, run_type, datetime.now().isoformat(timespec="seconds"), algorithm,
                    dataset_version, dump(hyperparameters), dump(pipeline_options or {}), dump(metrics),
                    dump(cv_summary) if cv_summary else None, train_time, model_path, notes,
                ),
            )
        return exp_id

    def to_frame(self) -> pd.DataFrame:
        with self._conn() as c:
            df = pd.read_sql_query("SELECT * FROM experiments ORDER BY created_at DESC", c)
        if df.empty:
            return df
        for col in ("hyperparameters", "pipeline_options", "metrics", "cv_results"):
            df[col] = df[col].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {})
        return df

    def flat_frame(self) -> pd.DataFrame:
        """One row per experiment with metrics expanded into columns."""
        df = self.to_frame()
        if df.empty:
            return df
        metrics = pd.json_normalize(df["metrics"]).add_prefix("test_")
        cv = pd.json_normalize(df["cv_results"].apply(lambda d: d.get("mean", {}) if d else {})).add_prefix("cv_")
        base = df.drop(columns=["metrics", "cv_results"]).reset_index(drop=True)
        return pd.concat([base, metrics, cv], axis=1)

    def delete_run(self, run_id: str) -> int:
        with self._conn() as c:
            cur = c.execute("DELETE FROM experiments WHERE run_id = ?", (run_id,))
            return cur.rowcount
