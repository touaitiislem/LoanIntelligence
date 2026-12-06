"""Page 2 – Data exploration."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CATEGORICAL_COLS, FEATURE_DESCRIPTIONS, NUMERIC_COLS, TARGET_COL
from src.data_analysis import approval_by_category, dtype_table, missing_table, numeric_correlations
from utils.app_state import raw_data
from utils.visualization import (
    DIVERGING, GOOD, CRITICAL, INK_2, OUTCOME_COLORS, YELLOW, callout, page_header, show, style_fig,
)

page_header("Data exploration", "Applicant & loan data explorer",
            "Interactive analysis of the raw historical dataset – exactly as published, before any cleaning.")

df = raw_data().copy()
df["Outcome"] = df[TARGET_COL].map({"Y": "Approved", "N": "Rejected"})

# ---------------------------------------------------------------- filters (one row)
f1, f2, f3, f4 = st.columns(4)
area = f1.multiselect("Property area", sorted(df["Property_Area"].unique()), placeholder="All")
edu = f2.multiselect("Education", sorted(df["Education"].unique()), placeholder="All")
ch = f3.multiselect("Credit history", ["1.0", "0.0", "Missing"], placeholder="All")
inc_max = float(df["ApplicantIncome"].max())
inc = f4.slider("Applicant income", 0.0, inc_max, (0.0, inc_max), step=500.0)

d = df
if area:
    d = d[d["Property_Area"].isin(area)]
if edu:
    d = d[d["Education"].isin(edu)]
if ch:
    chs = d["Credit_History"].map(lambda v: "Missing" if pd.isna(v) else f"{v:.1f}")
    d = d[chs.isin(ch)]
d = d[d["ApplicantIncome"].between(*inc)]
st.caption(f"{len(d)} of {len(df)} applications match the filters · approval rate {(d[TARGET_COL] == 'Y').mean():.1%}"
           if len(d) else "No applications match the filters.")
if d.empty:
    st.stop()

tabs = st.tabs(["Preview", "Target", "Numerical", "Categorical", "Income & loan", "Credit history", "Correlations", "Missing values", "Dictionary"])

with tabs[0]:
    st.dataframe(d.drop(columns=["Outcome"]), width="stretch", height=420, hide_index=True)
    st.dataframe(dtype_table(df.drop(columns=["Outcome"])), width="stretch", hide_index=True)

with tabs[1]:
    c1, c2 = st.columns([1, 2])
    counts = d["Outcome"].value_counts()
    with c1:
        fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.62,
                               marker=dict(colors=[OUTCOME_COLORS[k] for k in counts.index], line=dict(color="#0b0f17", width=2)),
                               textinfo="label+percent", sort=False))
        fig.update_layout(showlegend=False)
        show(style_fig(fig, 320, "Loan_Status distribution"))
    with c2:
        callout(
            f"<b>Class imbalance:</b> {counts.get('Approved', 0)} approved vs {counts.get('Rejected', 0)} rejected "
            f"(ratio ≈ {counts.get('Approved', 0) / max(counts.get('Rejected', 1), 1):.1f} : 1). A model that approves "
            "everyone already reaches ~69 % accuracy, so accuracy alone is misleading. The project uses stratified "
            "splits, class weighting and class-aware metrics (macro F1, balanced accuracy, false approval/rejection rates).",
            YELLOW,
        )

with tabs[2]:
    col = st.selectbox("Numeric feature", NUMERIC_COLS)
    log_x = st.toggle("Log scale", value=col in ("ApplicantIncome", "CoapplicantIncome", "LoanAmount"))
    c1, c2 = st.columns(2)
    with c1:
        x = np.log1p(d[col]) if log_x else d[col]
        fig = px.histogram(d.assign(_x=x), x="_x", color="Outcome", barmode="overlay", nbins=40, opacity=0.65,
                           color_discrete_map=OUTCOME_COLORS, labels={"_x": f"log(1+{col})" if log_x else col})
        show(style_fig(fig, 360, f"Distribution of {col}"))
    with c2:
        fig = px.box(d, x="Outcome", y=col, color="Outcome", color_discrete_map=OUTCOME_COLORS, points="outliers",
                     log_y=log_x)
        fig.update_layout(showlegend=False)
        show(style_fig(fig, 360, f"{col} by outcome"))
    st.dataframe(d[NUMERIC_COLS].describe().T.round(1), width="stretch")

with tabs[3]:
    col = st.selectbox("Categorical feature", CATEGORICAL_COLS + ["Credit_History"])
    g = approval_by_category(d, col)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(g, x=col, y="n", text="n", color_discrete_sequence=["#338ced"])
        fig.update_traces(textposition="outside")
        show(style_fig(fig, 340, f"Applications by {col}"))
    with c2:
        fig = px.bar(g, x=col, y="approval_rate", text=g["approval_rate"].map("{:.0%}".format),
                     color_discrete_sequence=[GOOD])
        fig.add_hline(y=(d[TARGET_COL] == "Y").mean(), line_dash="dot", line_color=INK_2,
                      annotation_text="overall", annotation_font_color=INK_2)
        fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.05]))
        show(style_fig(fig, 340, f"Approval rate by {col}"))

with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(d, x="ApplicantIncome", y="LoanAmount", color="Outcome", color_discrete_map=OUTCOME_COLORS,
                         log_x=True, log_y=True, opacity=0.75, hover_data=["Loan_ID", "CoapplicantIncome", "Credit_History"])
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="#0b0f17")))
        show(style_fig(fig, 400, "Applicant income vs loan amount (log–log)"))
    with c2:
        tot = d["ApplicantIncome"] + d["CoapplicantIncome"]
        fig = px.histogram(d.assign(TotalIncome=np.log1p(tot)), x="TotalIncome", color="Outcome", nbins=40,
                           barmode="overlay", opacity=0.65, color_discrete_map=OUTCOME_COLORS,
                           labels={"TotalIncome": "log(1 + household income)"})
        show(style_fig(fig, 400, "Household income distribution"))
    callout("Income and loan amount are strongly right-skewed with extreme values; on their own they separate "
            "approved and rejected applications only weakly – motivating ratio features such as loan-to-income.")

with tabs[5]:
    g = approval_by_category(d, "Credit_History")
    fig = px.bar(g, x="Credit_History", y="approval_rate", text=g["approval_rate"].map("{:.0%}".format),
                 color="Credit_History", color_discrete_map={"1.0": GOOD, "0.0": CRITICAL, "Missing": "#7b8494"},
                 hover_data=["n"])
    fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.05]), showlegend=False)
    show(style_fig(fig, 360, "Approval rate by credit history"))
    callout("<b>Credit_History is by far the strongest single signal.</b> Applicants whose history does not meet "
            "guidelines are almost always rejected. This dominance limits how much any model – or any cleaning – can "
            "improve on a simple rule; the benchmark reports that rule as a baseline.")

with tabs[6]:
    corr = numeric_correlations(d)
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
    show(style_fig(fig, 460, "Pearson correlation (numeric columns + approval indicator)"))

with tabs[7]:
    mt = missing_table(raw_data())
    mt = mt[mt.missing > 0]
    fig = px.bar(mt, x="missing", y="column", orientation="h", text=mt["missing_pct"].map("{:.1%}".format),
                 color_discrete_sequence=[YELLOW])
    fig.update_layout(yaxis=dict(autorange="reversed"))
    show(style_fig(fig, 340, "Missing values per column (full dataset)"))
    miss_rows = raw_data().isna().any(axis=1)
    rate_m = (raw_data().loc[miss_rows, TARGET_COL] == "Y").mean()
    rate_c = (raw_data().loc[~miss_rows, TARGET_COL] == "Y").mean()
    callout(f"Approval rate is {rate_m:.1%} for rows with at least one missing value vs {rate_c:.1%} for complete rows – "
            "missingness is not random enough to ignore, so the cleaned pipeline keeps explicit missing indicators.")

with tabs[8]:
    st.dataframe(pd.DataFrame({"column": FEATURE_DESCRIPTIONS.keys(), "meaning": FEATURE_DESCRIPTIONS.values()}),
                 width="stretch", hide_index=True)
