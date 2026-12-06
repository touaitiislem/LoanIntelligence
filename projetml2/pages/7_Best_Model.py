"""Page 7 – Best model intelligence."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATASET_LABELS
from src.explainability import aggregate_to_source, native_importance, shap_values, transformed
from src.model_selection import save_best_model
from src.models import MODEL_SPECS, PROBABILITY_LABELS
from utils.app_state import best_model, config, pipeline, require_benchmark, selection, split_data
from utils.helpers import fmt_num, fmt_pct
from utils.metrics import label
from utils.visualization import (
    CRITICAL, GOOD, INK_2, callout, kpi_row, model_color, page_header, section, show, style_fig,
)

bench = require_benchmark()
sel = selection()
best = sel["best"]
cfg = config(bench, best["config_id"])
spec = MODEL_SPECS[cfg["algorithm"]]
color = model_color(cfg["algorithm"])

page_header("Best model intelligence", f"{spec.name} · {DATASET_LABELS[cfg['dataset_version']]}",
            f"Winner under the current selection rule: CV {label(sel['metric'])} − {sel['stability_weight']} × std.")

_, deployed = best_model()
if deployed and deployed["config_id"] != cfg["config_id"]:
    st.warning(f"The model used for predictions is **{deployed['algorithm_name']} ({deployed['dataset_version']})**, "
               f"selected with {label(deployed['selection_metric'])}. The current rule selects a different winner.")
    if st.button("Deploy current winner for predictions", type="primary"):
        save_best_model(bench, sel)
        st.cache_data.clear()
        st.rerun()
elif deployed:
    st.success("This model is the one deployed for the prediction pages.", icon="✅")

m, cv = cfg["metrics"], cfg["cv"]
kpi_row([
    (f"CV {label(sel['metric'])}", fmt_num(cv["mean"][sel["metric"]]), f"± {fmt_num(cv['std'][sel['metric']])} (15 folds)", color),
    ("Test macro F1", fmt_num(m["macro_f1"]), f"95 % CI {fmt_num(cfg['test_ci95']['macro_f1'][0])}–{fmt_num(cfg['test_ci95']['macro_f1'][1])}"),
    ("Test ROC-AUC", fmt_num(m["roc_auc"]), f"95 % CI {fmt_num(cfg['test_ci95']['roc_auc'][0])}–{fmt_num(cfg['test_ci95']['roc_auc'][1])}"),
    ("False approval rate", fmt_pct(m["false_approval_rate"]), f"{m['fp']} of {m['fp'] + m['tn']} rejected cases", CRITICAL),
    ("False rejection rate", fmt_pct(m["false_rejection_rate"]), f"{m['fn']} of {m['fn'] + m['tp']} approved cases", GOOD),
])

section("Why this model won")
for r in sel["reasons"]:
    st.markdown(f"- {r}")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Strengths**")
    for s in spec.strengths:
        st.markdown(f"- {s}")
with c2:
    st.markdown("**Limitations**")
    for s in spec.limitations:
        st.markdown(f"- {s}")
callout(f"<b>Output type:</b> {PROBABILITY_LABELS[spec.probability_kind]}. Brier score on test: {fmt_num(m['brier'])}.")

with st.expander("Hyperparameters & pipeline"):
    st.json({"hyperparameters": cfg["hyperparameters"], "pipeline_options": cfg["pipeline_options"],
             "n_model_features": cfg["n_features_model"]})

section("Global explainability")
pipe = pipeline(cfg["model_path"])
X_train, X_test, y_train, y_test = split_data()


@st.cache_data(show_spinner="Computing SHAP values…")
def _shap(config_id: str, _mt: str):
    bg = X_train.sample(min(100, len(X_train)), random_state=42)
    sv = shap_values(pipe, X_test, bg)
    return sv, transformed(pipe, X_test)


sv, Xt = _shap(cfg["config_id"], cfg["experiment_id"])
tabs = st.tabs(["SHAP summary", "Native importance", "Grouped by source feature"])
with tabs[0]:
    if sv is None:
        st.info("SHAP is not available for this model.")
    else:
        top = sv.abs().mean().sort_values(ascending=False).head(12).index[::-1]
        fig = go.Figure()
        rng = np.random.default_rng(0)
        for i, f in enumerate(top):
            vals = Xt[f].astype(float)
            norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
            fig.add_scatter(x=sv[f], y=i + rng.uniform(-0.25, 0.25, len(sv)), mode="markers",
                            marker=dict(size=7, color=norm, colorscale=[[0, "#338ced"], [1, "#dc3c3d"]], opacity=0.85,
                                        line=dict(width=0.5, color="#0b0f17"),
                                        colorbar=dict(title="feature<br>value", tickvals=[0, 1], ticktext=["low", "high"]) if i == 0 else None,
                                        showscale=i == 0),
                            showlegend=False, hovertemplate=f"{f}<br>SHAP %{{x:.3f}}<extra></extra>")
        fig.add_vline(x=0, line_color=INK_2, line_width=1)
        fig.update_layout(yaxis=dict(tickvals=list(range(len(top))), ticktext=list(top)),
                          xaxis_title="SHAP value (→ pushes toward approval)")
        show(style_fig(fig, 520, "SHAP beeswarm – test split"))
        st.caption("Each dot is one test application. SHAP values are in the model's margin (log-odds) space; "
                   "they explain the model, not causal effects in the real world.")
with tabs[1]:
    ni = native_importance(pipe, list(Xt.columns)).head(20)
    kind = ni["kind"].iloc[0] if len(ni) else ""
    d = ni.iloc[::-1]
    colors = [GOOD if v > 0 else CRITICAL for v in d.signed] if "coefficient" in kind else color
    fig = go.Figure(go.Bar(x=d.signed, y=d.feature, orientation="h", marker_color=colors))
    fig.update_layout(xaxis_title=kind)
    show(style_fig(fig, 540, f"Top 20 – {kind}"))
    if "coefficient" in kind:
        st.caption("Green = increases the approval log-odds, red = decreases it, per one standard deviation of the "
                   "(scaled) feature. One-hot coefficients are relative to the other categories of the same feature.")
with tabs[2]:
    if sv is not None:
        agg = aggregate_to_source(pd.DataFrame({"feature": sv.columns, "v": sv.abs().mean().values}), "v").head(15).iloc[::-1]
        fig = go.Figure(go.Bar(x=agg.v, y=agg.source, orientation="h", marker_color=color))
        fig.update_layout(xaxis_title="sum of mean |SHAP| over one-hot columns")
        show(style_fig(fig, 480, "Importance by source feature"))

section("Test-set error analysis")
tp = pd.DataFrame(cfg["test_predictions"])
if tp["y_score"].notna().all():
    tp["error"] = np.select([(tp.y_pred == 1) & (tp.y_true == 0), (tp.y_pred == 0) & (tp.y_true == 1)],
                            ["False approval", "False rejection"], "Correct")
    errs = tp[tp.error != "Correct"].merge(X_test, left_on="loan_id", right_on="Loan_ID").drop(columns=["Loan_ID"])
    st.dataframe(errs.sort_values("y_score"), hide_index=True, width="stretch", height=300)
    st.caption("Reviewing misclassified applications is how analysts discover what the model cannot see "
               "(e.g. existing debts, collateral value, employment length – none of which are in the dataset).")
