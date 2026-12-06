"""Page 9 – Batch loan prediction from CSV."""
import io

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import ID_COL, REQUIRED_COLS, TARGET_COL
from src.prediction import MAX_BATCH_ROWS, predict_frame, validate_batch
from utils.app_state import best_model, split_data
from utils.visualization import OUTCOME_COLORS, callout, disclaimer, kpi_row, page_header, section, show, style_fig

page_header("Batch prediction", "Score a file of applications",
            "Upload a CSV with one application per row. The file is validated, every row is scored by the deployed "
            "model and the results can be downloaded.")

pipe, meta = best_model()
if pipe is None:
    st.warning("No deployed model. Run the official benchmark first.")
    st.stop()

with st.expander("Required format & template", expanded=False):
    st.markdown("Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLS) +
                f". Optional: `{ID_COL}`. Empty cells are allowed (imputed by the pipeline). "
                f"Maximum {MAX_BATCH_ROWS:,} rows. A `{TARGET_COL}` column, if present, is ignored for prediction.")
    tmpl = split_data()[1].head(15)  # real held-out applications, target removed
    st.download_button("Download template (15 held-out applications)", tmpl.to_csv(index=False).encode(),
                       "loan_applications_template.csv", "text/csv")

up = st.file_uploader("Applications CSV", type=["csv"])
if up is None:
    st.stop()

try:
    raw = pd.read_csv(io.BytesIO(up.getvalue()))
except Exception as e:  # malformed CSV
    st.error(f"Could not read the file as CSV: {e}")
    st.stop()
raw.columns = [str(c).strip() for c in raw.columns]

problems = validate_batch(raw)
errors = [p for p in problems if not p.startswith("Warning")]
for p in problems:
    (st.warning if p.startswith("Warning") else st.error)(p)
if errors:
    st.stop()

actual = raw[TARGET_COL] if TARGET_COL in raw else None
with st.spinner("Scoring applications…"):
    out = predict_frame(pipe, raw.drop(columns=[TARGET_COL], errors="ignore"), meta["algorithm"])

n_app = int((out.prediction == "Approved").sum())
kpi_row([
    ("Applications", f"{len(out):,}", up.name),
    ("Predicted approved", f"{n_app:,}", f"{n_app / len(out):.0%}"),
    ("Predicted rejected", f"{len(out) - n_app:,}", f"{1 - n_app / len(out):.0%}"),
    ("Mandatory reviews", f"{int(out.human_review.str.startswith('Required').sum()) if 'human_review' in out else '—'}",
     "borderline or high-risk approvals"),
])

c1, c2 = st.columns(2)
with c1:
    if "approval_score" in out:
        fig = px.histogram(out, x="approval_score", color="prediction", nbins=20, color_discrete_map=OUTCOME_COLORS)
        show(style_fig(fig, 320, "Score distribution"))
with c2:
    g = out.groupby(["RuleRiskTier", "prediction"]).size().reset_index(name="n")
    fig = px.bar(g, x="RuleRiskTier", y="n", color="prediction", color_discrete_map=OUTCOME_COLORS, barmode="group")
    show(style_fig(fig, 320, "Predictions by rule-based risk tier"))

if actual is not None and actual.isin(["Y", "N"]).all():
    acc = (out.prediction.map({"Approved": "Y", "Rejected": "N"}).values == actual.values).mean()
    callout(f"The file contains historical outcomes: agreement with {TARGET_COL} is <b>{acc:.1%}</b> on these rows. "
            "If these rows were part of training data this figure is optimistic.")

section("Results")
st.dataframe(out, hide_index=True, width="stretch", height=420,
             column_config={"approval_score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)})
st.download_button("⬇ Download predictions (CSV)", out.to_csv(index=False).encode(), "loan_predictions.csv", "text/csv",
                   type="primary")
st.caption(f"Score type: {meta['probability_kind']} — see Best Model Intelligence for calibration details.")
disclaimer()
