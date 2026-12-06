"""Page 6 – ML competition arena: the eight configurations head to head."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.comparison import improvement_table, leaderboard, paired_cv_differences
from src.config import DATASET_LABELS
from src.evaluation import cost_analysis
from src.model_selection import rank_configurations
from src.models import MODEL_SPECS
from utils.app_state import require_benchmark
from utils.metrics import CV_METRICS, SELECTION_METRICS, label
from utils.visualization import (
    CLEANED, CRITICAL, GOOD, INK_2, ORIGINAL, callout, model_color, page_header, section, show, style_fig,
)

page_header("ML competition arena", "Eight configurations, one fair contest",
            "Four algorithms × two dataset versions, trained on the same split and evaluated on the same folds. "
            "Ranking uses cross-validation; the held-out test split is reported alongside.")

bench = require_benchmark()

c1, c2, c3 = st.columns([2, 2, 3])
metric = c1.selectbox("Primary selection metric", SELECTION_METRICS, format_func=label,
                      index=SELECTION_METRICS.index(st.session_state.get("selection_metric", "macro_f1")))
weight = c2.slider("Stability penalty λ", 0.0, 2.0, float(st.session_state.get("stability_weight", 0.5)), 0.1,
                   help="score = CV mean − λ · CV std. Higher λ favours consistent models.")
st.session_state["selection_metric"], st.session_state["stability_weight"] = metric, weight
with c3:
    callout("Accuracy is never used alone: with 69 % approvals, approving everyone scores 0.69. "
            "Macro F1 (default) weighs approvals and rejections equally.")

ranked = rank_configurations(bench, metric, weight)

section("Leaderboard")
show_cols = ["rank", "model", "dataset", "selection_score", f"cv_{metric}", f"cv_{metric}_std", "accuracy", "precision",
             "recall", "f1", "macro_f1", "roc_auc", "log_loss", "false_approval_rate", "false_rejection_rate", "train_time"]
tbl = ranked[show_cols].copy()
tbl["dataset"] = tbl["dataset"].map(DATASET_LABELS)
st.dataframe(
    tbl, width="stretch", hide_index=True,
    column_config={
        "selection_score": st.column_config.ProgressColumn("selection score", format="%.3f",
                                                           min_value=float(tbl.selection_score.min()) - 0.02,
                                                           max_value=float(tbl.selection_score.max())),
        **{c: st.column_config.NumberColumn(format="%.3f") for c in show_cols[4:]},
        "train_time": st.column_config.NumberColumn("fit time (s)", format="%.3f"),
    },
)
bl = pd.DataFrame([{"baseline": b["name"], **{k: b["metrics"][k] for k in ("accuracy", "f1", "macro_f1", "false_approval_rate")}}
                   for b in bench["baselines"]])
with st.expander("Reference baselines (held-out test)"):
    st.dataframe(bl.round(3), hide_index=True, width="stretch")
    st.caption("The credit-history rule is a strong baseline on this dataset. Models should be judged on whether they "
               "beat it, not on absolute accuracy.")

lb = leaderboard(bench)
tab_names = ["Before vs after", "Improvement", "Precision & recall", "ROC & calibration", "Confusion matrices",
             "Cross-validation", "Error costs", "Training time"]
tabs = st.tabs(tab_names)

with tabs[0]:
    src = st.radio("Source", ["Cross-validation (train)", "Held-out test"], horizontal=True)
    cols = st.multiselect("Metrics", ["accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc"],
                          default=["accuracy", "f1", "macro_f1", "roc_auc"], format_func=label)
    if cols:
        fig = make_subplots(rows=1, cols=len(cols), subplot_titles=[label(c) for c in cols], shared_yaxes=True)
        for i, m in enumerate(cols, start=1):
            col = f"cv_{m}" if src.startswith("Cross") and f"cv_{m}" in lb else m
            for v, color in (("original", ORIGINAL), ("cleaned", CLEANED)):
                d = lb[lb.dataset == v].sort_values("model")
                err = d.get(f"cv_{m}_std") if col.startswith("cv_") else None
                fig.add_bar(x=d.model, y=d[col], marker_color=color, name=DATASET_LABELS[v], showlegend=i == 1,
                            error_y=None if err is None else dict(array=err, color=INK_2, thickness=1),
                            hovertemplate="%{x}: %{y:.3f}<extra>" + DATASET_LABELS[v] + "</extra>", row=1, col=i)
        fig.update_layout(barmode="group", yaxis=dict(range=[0.4, 1.0]))
        style_fig(fig, 440).update_layout(legend=dict(yanchor="top", y=-0.28, xanchor="left", x=0))
        show(fig)

with tabs[1]:
    imp_src = st.radio("Improvement measured on", ["cv", "test"], horizontal=True,
                       format_func=lambda s: "Cross-validation means" if s == "cv" else "Held-out test")
    ms = ["accuracy", "precision", "recall", "f1", "macro_f1", "roc_auc"] + (["log_loss", "false_approval_rate"] if imp_src == "test" else [])
    imp = improvement_table(bench, ms, imp_src)
    heat = imp.set_index("model")[[f"{m}_improvement" for m in ms]]
    heat.columns = [label(m) for m in ms]
    lim = float(np.nanmax(np.abs(heat.values))) or 0.01
    fig = px.imshow(heat, text_auto="+.3f", color_continuous_scale=[[0, CRITICAL], [0.5, "#2a3140"], [1, GOOD]],
                    zmin=-lim, zmax=lim, aspect="auto")
    show(style_fig(fig, 320, "Improvement = after − before (sign flipped for error metrics: + always means better)"))
    pc = paired_cv_differences(bench, metric)
    st.markdown(f"**Paired fold-by-fold comparison – CV {label(metric)}**")
    st.dataframe(pc.drop(columns=["algorithm"]).round(3), hide_index=True, width="stretch")
    st.caption("Both pipelines are evaluated on identical folds, so per-fold differences are paired. The corrected t "
               "statistic (Nadeau & Bengio, 2003) accounts for overlapping training sets; |t| < 2 means the "
               "difference is not statistically reliable.")

with tabs[2]:
    fig = go.Figure()
    for _, r in lb.iterrows():
        fig.add_scatter(x=[r.recall], y=[r.precision], mode="markers+text", text=[f"{MODEL_SPECS[r.algorithm].name[:3]}·{r.dataset[0].upper()}"],
                        textposition="top center", textfont=dict(color=INK_2, size=11),
                        marker=dict(size=14, color=model_color(r.algorithm), symbol="circle" if r.dataset == "cleaned" else "circle-open",
                                    line=dict(width=2, color=model_color(r.algorithm))),
                        name=f"{r.model} ({r.dataset})",
                        hovertemplate=f"{r.model} – {r.dataset}<br>recall %{{x:.3f}}<br>precision %{{y:.3f}}<extra></extra>")
    fig.update_layout(xaxis_title="Recall (approve) – fewer false rejections →", yaxis_title="Precision (approve) – fewer false approvals →",
                      showlegend=False)
    show(style_fig(fig, 460, "Precision vs recall of the approval class (filled = cleaned, open = original)"))
    callout("<b>Business reading.</b> Low precision → the model approves applicants who were historically rejected "
            "(potential credit losses). Low recall → creditworthy applicants are turned away (lost revenue, customer "
            "harm, possible fairness issues). Class weighting deliberately trades a little recall for precision.")

with tabs[3]:
    c1, c2 = st.columns(2)
    for col, version in ((c1, "original"), (c2, "cleaned")):
        with col:
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=INK_2, width=1), showlegend=False)
            for c in bench["configurations"]:
                if c["dataset_version"] != version or not c["curves"]:
                    continue
                r = c["curves"]["roc"]
                fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", line=dict(width=2, color=model_color(c["algorithm"])),
                                name=f"{c['algorithm_name']} ({c['metrics']['roc_auc']:.3f})")
            fig.update_layout(xaxis_title="False approval rate (FPR)", yaxis_title="True approval rate (TPR)")
            show(style_fig(fig, 400, f"ROC – {DATASET_LABELS[version]}"), key=f"roc_{version}")
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color=INK_2, width=1), showlegend=False)
    for c in bench["configurations"]:
        if c["dataset_version"] == "cleaned" and c["curves"]:
            k = c["curves"]["calibration"]
            fig.add_scatter(x=k["mean_predicted"], y=k["fraction_positive"], mode="lines+markers",
                            line=dict(width=2, color=model_color(c["algorithm"])), marker=dict(size=8),
                            name=f"{c['algorithm_name']} (Brier {c['metrics']['brier']:.3f})")
    fig.update_layout(xaxis_title="Mean predicted score", yaxis_title="Observed approval rate")
    show(style_fig(fig, 400, "Calibration (reliability) – cleaned data, test split"))
    st.caption("Only scores close to the diagonal can be read as probabilities. Tree scores (RF, XGBoost) are labelled "
               "‘scores’ in the prediction pages for that reason. With 123 test rows each point averages ~15 cases.")

with tabs[4]:
    for version in ("original", "cleaned"):
        st.markdown(f"**{DATASET_LABELS[version]}**")
        cols = st.columns(4)
        for col, c in zip(cols, [c for c in bench["configurations"] if c["dataset_version"] == version]):
            m = c["metrics"]
            z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            fig = go.Figure(go.Heatmap(z=z, x=["Pred. reject", "Pred. approve"], y=["Actual reject", "Actual approve"],
                                       text=[[f"TN {z[0][0]}", f"FP {z[0][1]}<br>false approvals"],
                                             [f"FN {z[1][0]}<br>false rejections", f"TP {z[1][1]}"]],
                                       texttemplate="%{text}", colorscale=[[0, "#141a24"], [1, model_color(c["algorithm"])]],
                                       showscale=False, xgap=2, ygap=2))
            fig.update_layout(yaxis=dict(autorange="reversed"))
            with col:
                show(style_fig(fig, 260, c["algorithm_name"]), key=f"cm_{c['config_id']}")

with tabs[5]:
    cvm = st.selectbox("CV metric", CV_METRICS, index=CV_METRICS.index("macro_f1"), format_func=label)
    rows = []
    for c in bench["configurations"]:
        for v in c["cv"]["per_fold"][cvm]:
            rows.append({"config": f"{c['algorithm_name']} · {c['dataset_version']}", "algorithm": c["algorithm"],
                         "dataset": c["dataset_version"], "value": v})
    d = pd.DataFrame(rows)
    fig = px.box(d, x="config", y="value", color="dataset", points="all",
                 color_discrete_map={"original": ORIGINAL, "cleaned": CLEANED})
    fig.update_layout(yaxis_title=label(cvm), xaxis_title="")
    show(style_fig(fig, 440, f"Distribution over {len(c['cv']['per_fold'][cvm])} CV folds"))

with tabs[6]:
    e1, e2 = st.columns(2)
    cost_fp = e1.number_input("Cost of one false approval", 0.0, 1e6, 5.0, 0.5,
                              help="e.g. expected credit loss of a bad loan (relative units)")
    cost_fn = e2.number_input("Cost of one false rejection", 0.0, 1e6, 1.0, 0.5,
                              help="e.g. lost margin + customer impact of turning away a good applicant")
    cost = lb.assign(total_cost=lb.fp * cost_fp + lb.fn * cost_fn).sort_values("total_cost")
    fig = go.Figure()
    for v, color in (("original", ORIGINAL), ("cleaned", CLEANED)):
        d = cost[cost.dataset == v].sort_values("model")
        fig.add_bar(x=d.model, y=d.total_cost, name=DATASET_LABELS[v], marker_color=color,
                    customdata=np.stack([d.fp, d.fn], axis=1),
                    hovertemplate="%{x}<br>cost %{y:.1f}<br>FP %{customdata[0]} · FN %{customdata[1]}<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title="Total misclassification cost (test, threshold 0.5)")
    show(style_fig(fig, 380))
    cfg_id = st.selectbox("Cost vs decision threshold for", [c["config_id"] for c in bench["configurations"]],
                          format_func=lambda i: f"{MODEL_SPECS[i.split('__')[1]].name} · {i.split('__')[0]}")
    c = next(c for c in bench["configurations"] if c["config_id"] == cfg_id)
    tp = c["test_predictions"]
    if tp["y_score"]:
        ca = cost_analysis(tp["y_true"], tp["y_score"], cost_fp, cost_fn)
        fig = go.Figure()
        fig.add_scatter(x=ca.threshold, y=ca.total_cost, mode="lines", line=dict(width=2, color=CLEANED), name="total cost")
        fig.add_scatter(x=ca.threshold, y=ca.false_approvals * cost_fp, mode="lines", line=dict(width=2, color=CRITICAL, dash="dot"), name="false approvals")
        fig.add_scatter(x=ca.threshold, y=ca.false_rejections * cost_fn, mode="lines", line=dict(width=2, color=GOOD, dash="dot"), name="false rejections")
        fig.update_layout(xaxis_title="Approval threshold on score", yaxis_title="Cost")
        show(style_fig(fig, 360))
        st.caption("Illustrative only: a production threshold must be chosen on validation data, never on the test set.")

with tabs[7]:
    fig = go.Figure()
    for v, color in (("original", ORIGINAL), ("cleaned", CLEANED)):
        d = lb[lb.dataset == v].sort_values("model")
        fig.add_bar(x=d.model, y=d.train_time, name=DATASET_LABELS[v], marker_color=color,
                    hovertemplate="%{x}: %{y:.3f}s<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title="Fit time on 491 rows (s)")
    show(style_fig(fig, 360))
    st.caption("Fit time of the full pipeline (preprocessing + model) once, excluding cross-validation. Passive Aggressive "
               "includes its calibration folds.")
