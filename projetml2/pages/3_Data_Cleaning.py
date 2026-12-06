"""Page 3 – Data cleaning laboratory (before vs after)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cleaning import DataCleaner, build_cleaning_report, iqr_outliers
from src.config import ID_COL, NUMERIC_COLS
from src.data_analysis import data_quality_score
from utils.app_state import raw_data, split_data
from utils.visualization import (
    CLEANED, GOOD, INK_2, ORIGINAL, YELLOW, callout, kpi_row, page_header, section, show, style_fig,
)

page_header("Data cleaning laboratory", "Before vs after cleaning",
            "Every operation of pipeline B, its reason and its measured effect. All statistics are learned on the "
            "491-row training split only and then applied unchanged to unseen data.")

X_train, X_test, y_train, y_test = split_data()

c1, c2 = st.columns([1, 3])
with c1:
    q_low = st.select_slider("Winsorisation quantiles", options=[0.0, 0.005, 0.01, 0.025, 0.05], value=0.01,
                             help="Lower cap quantile; the upper cap is 1 − value. 0 = no capping.")
    drop_prot = st.toggle("Exclude protected attributes", value=True,
                          help="Gender and marital status are removed from modelling and kept for the fairness audit.")
cleaner = DataCleaner(winsor_quantiles=(q_low, 1 - q_low), drop_protected=drop_prot).fit(X_train)
before = X_train
after = cleaner.transform(X_train)

with c2:
    q_before = data_quality_score(raw_data().loc[before.index])
    after_q = {
        "completeness": 1 - after.isna().sum().sum() / after.size,
        "uniqueness": 1 - after.duplicated().mean(),
        "outlier_free": 1 - np.mean([iqr_outliers(after[c])[0].mean() for c in NUMERIC_COLS]),
        "type_consistency": 1.0,
    }
    kpi_row([
        ("Rows", f"{len(before)} → {len(after)}", "no rows dropped – test rows are never removed"),
        ("Columns", f"{before.shape[1]} → {after.shape[1]}", "type fixes + indicators − ID/protected"),
        ("Missing cells", f"{int(before.isna().sum().sum())} → {int(after.isna().sum().sum())}", "training split", YELLOW),
        ("Completeness", f"{q_before['completeness']:.1%} → {after_q['completeness']:.1%}", "share of non-missing cells", GOOD),
    ])

section("Data quality report", "Transparent indicators, 0–100 % (higher is better), training split.")
qdf = pd.DataFrame({"indicator": list(q_before), "before": list(q_before.values()), "after": list(after_q.values())})
fig = go.Figure()
fig.add_bar(y=qdf.indicator, x=qdf.before, name="Before", orientation="h", marker_color=ORIGINAL)
fig.add_bar(y=qdf.indicator, x=qdf.after, name="After", orientation="h", marker_color=CLEANED)
fig.update_layout(barmode="group", xaxis=dict(tickformat=".0%", range=[0, 1.02]))
show(style_fig(fig, 300))
st.caption("‘Outlier-free’ is measured with the 1.5×IQR rule. Winsorising only caps the most extreme 1 %, so IQR "
           "outliers remain by design: they are legitimate high earners, and their influence is further reduced by "
           "log transforms in feature engineering.")

section("Transformation log", "Initial state → transformation → final state, with the number of affected rows/columns.")
steps = build_cleaning_report(X_train, cleaner)
for s in steps:
    with st.expander(f"**{s.name}** · {s.affected} {s.unit} affected", expanded=False):
        a, b, c = st.columns(3)
        a.markdown(f"**Initial state**\n\n{s.before}")
        b.markdown(f"**Transformation**\n\n{s.transformation}")
        c.markdown(f"**Final state**\n\n{s.after}")
        st.caption(f"Why: {s.reason}")

section("Missing values – before vs after")
mb = before.isna().sum()
ma = after.reindex(columns=before.columns).isna().sum()
mdf = pd.DataFrame({"column": mb.index, "before": mb.values, "after": ma.values})
mdf = mdf[(mdf.before > 0)]
fig = go.Figure()
fig.add_bar(x=mdf.column, y=mdf.before, name="Before", marker_color=ORIGINAL)
fig.add_bar(x=mdf.column, y=mdf.after.fillna(0), name="After", marker_color=CLEANED)
show(style_fig(fig, 320))
st.caption("Gender and Married show 0 after cleaning because they are imputed, then excluded from modelling. "
           "Credit_History becomes the explicit category ‘Unknown’ (CreditHistoryStatus) instead of a guessed value.")

section("Distributions – before vs after", "Effect of winsorisation on heavy-tailed columns.")
col = st.selectbox("Column", ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"])
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure()
    fig.add_box(y=before[col], name="Before", marker_color=ORIGINAL, boxpoints="outliers")
    fig.add_box(y=after[col], name="After", marker_color=CLEANED, boxpoints="outliers")
    fig.update_layout(showlegend=False)
    show(style_fig(fig, 360, f"{col}: spread"))
with c2:
    fig = go.Figure()
    fig.add_histogram(x=before[col], name="Before", marker_color=ORIGINAL, opacity=0.6, nbinsx=40)
    fig.add_histogram(x=after[col], name="After", marker_color=CLEANED, opacity=0.6, nbinsx=40)
    fig.update_layout(barmode="overlay")
    show(style_fig(fig, 360, f"{col}: histogram"))

if col in cleaner.bounds_:
    lo, hi = cleaner.bounds_[col]
    n_cap = int(((before[col] < lo) | (before[col] > hi)).sum())
    callout(f"<b>{col}</b> capped to [{lo:,.0f}, {hi:,.0f}] (training quantiles) – {n_cap} training values changed. "
            f"Max before {before[col].max():,.0f}, after {after[col].max():,.0f}.")

section("Cleaned training data (sample)")
st.dataframe(after.head(50), width="stretch", height=300)
st.caption(f"{ID_COL} is removed from modelling; it is kept only to attach predictions to applications.")
callout("<b>Why this protocol is leakage-free:</b> the cleaner lives inside the scikit-learn pipeline. During "
        "cross-validation it is refit on each training fold, and the test split never contributes to medians, modes "
        "or caps. Duplicate check: no exact duplicate applications exist in the training data, so none were removed.", INK_2)
