"""Page 4 – Feature engineering studio."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_selection import mutual_info_classif

from src.cleaning import DataCleaner
from src.config import DEFAULT_ANNUAL_INTEREST_RATE, FEATURE_COLS
from src.feature_engineering import (
    FEATURE_GROUPS, FinancialFeatureEngineer, describe_engineered_features,
)
from src.financial_features import FEATURE_CATALOG, compute_financial_features
from src.models import MODEL_SPECS
from utils.app_state import benchmark, split_data
from utils.visualization import (
    BLUE, DIVERGING, GOOD, INK_2, OUTCOME_COLORS, callout, kpi_row, model_color, page_header, section, show, style_fig,
)

page_header("Feature engineering studio", "Financial features from raw application data",
            "Income, loan, credit-risk and interaction features – each with its financial meaning, distribution and "
            "relationship with the historical decision. Computed on the training split only.")

X_train, X_test, y_train, y_test = split_data()

c1, c2 = st.columns([1, 2])
with c1:
    rate = st.slider("Assumed annual interest rate", 0.0, 0.20, DEFAULT_ANNUAL_INTEREST_RATE, 0.005, format="%.3f",
                     help="The dataset has no interest rate. Installments use this documented assumption.")
    groups = st.multiselect("Feature groups", FEATURE_GROUPS, default=FEATURE_GROUPS)
with c2:
    callout("<b>Leakage guard.</b> No feature uses Loan_Status. Learned parameters (income tercile cut-offs, ratio "
            "caps) are fitted on training data. The target appears on this page only to <i>describe</i> features, "
            "never to construct them.")

cleaner = DataCleaner().fit(X_train)
Xc = cleaner.transform(X_train)
feats = compute_financial_features(Xc, rate)
fe = FinancialFeatureEngineer(annual_rate=rate, groups=tuple(groups) or ("Income",)).fit(Xc)
model_input = fe.transform(Xc)
outcome = np.where(y_train.values == 1, "Approved", "Rejected")

kpi_row([
    ("Original inputs", f"{len(FEATURE_COLS)}", "columns in the raw file (excl. ID & target)"),
    ("Engineered features", f"{len(FEATURE_CATALOG)}", "documented in the catalogue below"),
    ("Model input (pre-encoding)", f"{model_input.shape[1]}", f"{len(fe.numeric_features_)} numeric · {len(fe.categorical_features_)} categorical"),
    ("Median installment / income", f"{feats['InstallmentToIncome'].median():.1%}", f"at {rate:.1%} assumed rate", GOOD),
])

section("Feature catalogue", "Financial meaning and rationale for every generated feature.")
cat = describe_engineered_features()
cat = cat[cat.group.isin(groups)] if groups else cat
st.dataframe(cat, width="stretch", hide_index=True, height=320)

section("Explore a feature", "Distribution and relationship with the historical decision (training split).")
numeric_feats = [c for c in feats.columns if feats[c].nunique() > 2]
sel = st.selectbox("Feature", numeric_feats, index=numeric_feats.index("InstallmentToIncome"))
meta = FEATURE_CATALOG.get(sel, {})
st.caption(f"**{meta.get('group', '')}** · {meta.get('meaning', '')} — *{meta.get('why', '')}*")
s = feats[sel]
c1, c2 = st.columns(2)
with c1:
    clip_hi = s.quantile(0.99)
    fig = px.histogram(pd.DataFrame({sel: s.clip(upper=clip_hi), "Outcome": outcome}), x=sel, color="Outcome",
                       nbins=40, barmode="overlay", opacity=0.65, color_discrete_map=OUTCOME_COLORS)
    show(style_fig(fig, 340, f"{sel} (display capped at 99th pct.)"))
with c2:
    q = pd.qcut(s.rank(method="first"), 5, labels=["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"])
    g = pd.DataFrame({"q": q, "y": y_train.values}).groupby("q", observed=True)["y"].agg(["mean", "size"]).reset_index()
    fig = px.bar(g, x="q", y="mean", text=g["mean"].map("{:.0%}".format), color_discrete_sequence=[GOOD],
                 hover_data={"size": True})
    fig.add_hline(y=y_train.mean(), line_dash="dot", line_color=INK_2, annotation_text="overall",
                  annotation_font_color=INK_2)
    fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.05], title="approval rate"), xaxis_title=f"{sel} quintile")
    show(style_fig(fig, 340, "Approval rate by quintile"))

section("Univariate signal strength", "Mutual information with the decision – raw columns vs engineered features (training split).")
num_raw = Xc[["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Dependents_num"]]
cand = pd.concat([num_raw, feats[numeric_feats]], axis=1).fillna(0)
mi = mutual_info_classif(cand, y_train, random_state=42, n_neighbors=5)
mi_df = pd.DataFrame({"feature": cand.columns, "mutual_information": mi,
                      "type": ["raw" if c in num_raw.columns else "engineered" for c in cand.columns]})
mi_df = mi_df.sort_values("mutual_information", ascending=True)
fig = px.bar(mi_df, x="mutual_information", y="feature", color="type", orientation="h",
             color_discrete_map={"raw": "#7b8494", "engineered": BLUE})
show(style_fig(fig, 560))
callout("Credit_History is excluded here (it is categorical and dominates every other signal). Mutual information "
        "is noisy with 491 rows: treat small differences as ties. Affordability ratios carry signal that raw income "
        "and loan amount do not show separately.")

section("Correlation between engineered features", "Basis for the correlation filter (|r| > 0.95 → later feature dropped).")
corr = feats[numeric_feats].corr()
fig = px.imshow(corr, color_continuous_scale=DIVERGING, zmin=-1, zmax=1, aspect="auto")
show(style_fig(fig, 560))

bench = benchmark()
cfgs = [c for c in (bench or {}).get("configurations", []) if c["dataset_version"] == "cleaned"]
if cfgs:
    dropped = cfgs[0].get("feature_selection_dropped", {})
    if dropped:
        st.markdown("**Removed by feature selection (benchmark run, after one-hot encoding):**")
        st.dataframe(pd.DataFrame({"feature": dropped.keys(), "reason": dropped.values()}), hide_index=True, width="stretch")

    section("Feature importance in the trained cleaned-data models", "Mean |SHAP| on the test split, top 15 per model.")
    tabs = st.tabs([MODEL_SPECS[c["algorithm"]].name for c in cfgs])
    for tab, c in zip(tabs, cfgs):
        with tab:
            imp = pd.DataFrame(c.get("shap_importance") or [])
            if imp.empty:
                st.info("SHAP importance not available for this model.")
                continue
            imp = imp.head(15).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=model_color(c["algorithm"])))
            fig.update_layout(xaxis_title="mean |SHAP| (log-odds / margin)")
            show(style_fig(fig, 460), key=f"fe_imp_{c['config_id']}")
else:
    st.info("Run the benchmark to see learned feature importances.")
