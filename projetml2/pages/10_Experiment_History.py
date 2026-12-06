"""Page 10 – Experiment history (SQLite tracker)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import DATASET_LABELS
from src.experiment_tracker import ExperimentTracker
from src.models import MODEL_SPECS
from utils.metrics import label
from utils.visualization import CLEANED, ORIGINAL, kpi_row, page_header, section, show, style_fig

page_header("Experiment history", "Every training run, tracked",
            "All experiments are stored in SQLite (models/results/experiments.db) with hyperparameters, metrics, "
            "cross-validation summary and training time.")

tracker = ExperimentTracker()
df = tracker.flat_frame()
if df.empty:
    st.info("No experiments recorded yet.")
    st.stop()

df["model"] = df["algorithm"].map(lambda k: MODEL_SPECS[k].name)
kpi_row([
    ("Experiments", f"{len(df)}", "configurations trained"),
    ("Runs", f"{df.run_id.nunique()}", f"{(df.run_type == 'benchmark').sum()} benchmark configs"),
    ("Best test macro F1", f"{df['test_macro_f1'].max():.3f}", df.loc[df['test_macro_f1'].idxmax(), 'model']),
    ("Best CV macro F1", f"{df['cv_macro_f1'].max():.3f}", df.loc[df['cv_macro_f1'].idxmax(), 'model']),
])

f1, f2, f3 = st.columns(3)
algos = f1.multiselect("Algorithm", sorted(df.model.unique()), placeholder="All")
vers = f2.multiselect("Dataset version", sorted(df.dataset_version.unique()), placeholder="All")
runs = f3.multiselect("Run", df.run_id.unique().tolist(), placeholder="All")
d = df.copy()
if algos:
    d = d[d.model.isin(algos)]
if vers:
    d = d[d.dataset_version.isin(vers)]
if runs:
    d = d[d.run_id.isin(runs)]

cols = ["experiment_id", "created_at", "run_id", "run_type", "model", "dataset_version", "test_accuracy", "test_f1",
        "test_macro_f1", "test_roc_auc", "cv_macro_f1", "cv_roc_auc", "train_time"]
st.dataframe(d[[c for c in cols if c in d]].round(4), hide_index=True, width="stretch", height=360)

section("Compare experiments")
metric = st.selectbox("Metric", ["test_macro_f1", "test_f1", "test_roc_auc", "cv_macro_f1", "cv_roc_auc", "test_accuracy"],
                      format_func=lambda c: ("Test " if c.startswith("test") else "CV ") + label(c.split("_", 1)[1]))
fig = px.strip(d, x="model", y=metric, color="dataset_version", hover_data=["experiment_id", "run_id", "created_at"],
               color_discrete_map={"original": ORIGINAL, "cleaned": CLEANED})
fig.update_traces(marker=dict(size=11, line=dict(width=1, color="#0b0f17")))
show(style_fig(fig, 380))

section("Experiment details")
exp = st.selectbox("Experiment", d.experiment_id.tolist(),
                   format_func=lambda e: f"{e} · {d.set_index('experiment_id').loc[e, 'model']} · "
                                         f"{DATASET_LABELS[d.set_index('experiment_id').loc[e, 'dataset_version']]}")
full = tracker.to_frame().set_index("experiment_id").loc[exp]
c1, c2, c3 = st.columns(3)
c1.markdown("**Hyperparameters**")
c1.json(full["hyperparameters"])
c2.markdown("**Test metrics**")
c2.json({k: round(v, 4) if isinstance(v, float) else v for k, v in full["metrics"].items()})
c3.markdown("**Cross-validation (mean ± std)**")
cvr = full["cv_results"] or {}
if cvr:
    c3.dataframe(pd.DataFrame({"mean": cvr["mean"], "std": cvr["std"]}).round(4), width="stretch")
if full["pipeline_options"]:
    st.markdown("**Pipeline B options**")
    st.json(full["pipeline_options"])
st.download_button("Export history (CSV)", d.to_csv(index=False).encode(), "experiment_history.csv", "text/csv")
