"""Page 11 – Interactive project presentation (jury mode). All figures come from the saved benchmark."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.cleaning import DataCleaner, build_cleaning_report
from src.comparison import improvement_table, paired_cv_differences
from src.config import DATASET_LABELS, DATASET_NAME
from src.data_analysis import approval_by_category, overview
from src.financial_features import FEATURE_CATALOG
from src.models import MODEL_KEYS, MODEL_SPECS
from utils.app_state import benchmark, raw_data, selection, split_data
from utils.helpers import fmt_num, fmt_pct, fmt_signed
from utils.metrics import label
from utils.prediction_ui import application_form, render_prediction
from utils.visualization import (
    BLUE, CLEANED, CRITICAL, GOOD, INK, INK_2, ORIGINAL, OUTCOME_COLORS, YELLOW, callout, kpi_row, model_color, show,
    style_fig, workflow,
)

bench = benchmark()
sel = selection()
df = raw_data()
ov = overview(df)
metric = sel["metric"] if sel else "macro_f1"

# ------------------------------------------------------------------ chrome
st.markdown(f"""
<style>
[class*="st-key-slide_"] {{ animation: slidein .45s ease; min-height: 68vh; }}
@keyframes slidein {{ from {{ opacity: 0; transform: translateX(18px); }} to {{ opacity: 1; transform: none; }} }}
.slide-num {{ color:{BLUE}; font-weight:700; letter-spacing:.14em; font-size:.8rem; }}
.slide-title {{ font-size: 2.35rem; font-weight: 800; color:{INK}; letter-spacing:-.03em; line-height:1.1; margin:6px 0 4px 0; }}
.slide-sub {{ color:{INK_2}; font-size:1.1rem; margin-bottom: 18px; }}
.slide-big {{ font-size: 1.15rem; line-height: 1.7; color:{INK}; }}
.slide-big li {{ margin-bottom: 6px; }}
</style>""", unsafe_allow_html=True)

present = st.toggle("🎬 Presentation mode (hide sidebar)", key="present")
if present:
    st.markdown("<style>[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl']{display:none}"
                ".block-container{max-width:1500px;padding-top:1rem}</style>", unsafe_allow_html=True)


def head(n: int, title: str, sub: str = "") -> None:
    st.markdown(f'<div class="slide-num">SLIDE {n:02d} / 14</div><div class="slide-title">{title}</div>'
                f'<div class="slide-sub">{sub}</div>', unsafe_allow_html=True)


def bullets(items: list[str]) -> None:
    st.markdown('<div class="slide-big"><ul>' + "".join(f"<li>{i}</li>" for i in items) + "</ul></div>",
                unsafe_allow_html=True)


def need_bench() -> bool:
    if bench is None:
        st.warning("Run the official benchmark first – results slides show only real experiment output.")
        return False
    return True


def results_slide(version: str) -> None:
    if not need_bench():
        return
    rows = []
    for c in bench["configurations"]:
        if c["dataset_version"] != version:
            continue
        m, cv = c["metrics"], c["cv"]
        rows.append({"Model": c["algorithm_name"], "Accuracy": m["accuracy"], "Precision": m["precision"],
                     "Recall": m["recall"], "F1": m["f1"], "Macro F1": m["macro_f1"], "ROC-AUC": m["roc_auc"],
                     "CV macro F1": f"{cv['mean']['macro_f1']:.3f} ± {cv['std']['macro_f1']:.3f}",
                     "False approvals": m["fp"], "False rejections": m["fn"], "_key": c["algorithm"]})
    t = pd.DataFrame(rows)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(t.drop(columns=["_key"]), hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.3f")
                                    for k in ["Accuracy", "Precision", "Recall", "F1", "Macro F1", "ROC-AUC"]})
    with c2:
        fig = go.Figure()
        for _, r in t.iterrows():
            fig.add_bar(x=["F1", "Macro F1", "ROC-AUC"], y=[r["F1"], r["Macro F1"], r["ROC-AUC"]], name=r["Model"],
                        marker_color=model_color(r["_key"]))
        fig.update_layout(barmode="group", yaxis=dict(range=[0.5, 1]))
        show(style_fig(fig, 340, "Held-out test (123 applications)"), key=f"res_{version}")


# ------------------------------------------------------------------ slides
def s1():
    head(1, "Intelligent Loan Approval Predictor", "From raw financial data to intelligent, explainable decisions")
    c1, c2 = st.columns([3, 2])
    with c1:
        bullets([
            "<b>Problem.</b> Lenders must decide quickly and consistently whether an applicant can repay – manual "
            "review is slow, inconsistent and hard to audit.",
            "<b>Opportunity.</b> Historical decisions contain patterns a model can learn – <i>if</i> the data is "
            "cleaned and represented well.",
            "<b>Risk.</b> A wrong approval costs money; a wrong rejection harms a customer and can be discriminatory.",
            "<b>Our answer.</b> A transparent experimentation platform that measures, compares, explains – and leaves "
            "the final decision to a human.",
        ])
    with c2:
        kpi_row([("Applications", f"{ov['n_rows']}", "historical"), ("Approval rate", fmt_pct(ov["approval_rate"]), "Y")], 2)
        st.write("")
        kpi_row([("Algorithms", "4", "competing"), ("Configurations", "8", "4 × 2 pipelines")], 2)


def s2():
    head(2, "Project objectives", "One scientific question, four concrete goals")
    callout("<b>Research question:</b> How much can data cleaning and feature engineering improve ML performance in "
            "loan approval prediction – and which algorithm provides the most reliable predictions?")
    bullets([
        "🎯 <b>Predict</b> loan outcomes (approved / rejected) from information available at application time.",
        "⚔️ <b>Compare four algorithms</b>: XGBoost, Passive Aggressive, Random Forest, Logistic Regression.",
        "🧹 <b>Quantify the impact of data cleaning</b> – original vs cleaned+engineered data, same split, same folds.",
        "🏆 <b>Select the best model</b> automatically with a stability-aware, non-accuracy criterion.",
        "⚖️ <b>Explain and audit</b> every prediction (SHAP, coefficients, fairness by group).",
    ])


def s3():
    head(3, "The dataset", DATASET_NAME)
    c1, c2 = st.columns([2, 3])
    with c1:
        kpi_row([("Rows", f"{ov['n_rows']}", "applications"), ("Features", f"{ov['n_features']}", "+ ID + target")], 2)
        st.write("")
        kpi_row([("Missing cells", f"{ov['missing_cells']}", f"{ov['rows_with_missing']} rows", YELLOW),
                 ("Duplicates", f"{ov['duplicates']}", "exact")], 2)
        st.caption("Source: public Analytics Vidhya / Kaggle practice dataset (Dream Housing Finance).")
    with c2:
        st.dataframe(pd.DataFrame([
            ("Income", "ApplicantIncome, CoapplicantIncome", "numeric, monthly"),
            ("Loan", "LoanAmount (thousands), Loan_Amount_Term (months)", "numeric"),
            ("Credit", "Credit_History", "1 = meets guidelines"),
            ("Profile", "Education, Self_Employed, Dependents, Property_Area", "categorical"),
            ("Protected", "Gender, Married", "audited only"),
            ("Target", "Loan_Status", "Y / N"),
        ], columns=["Group", "Columns", "Type"]), hide_index=True, width="stretch")


def s4():
    head(4, "Data exploration", "What the raw data tells us before any modelling")
    c1, c2 = st.columns(2)
    with c1:
        g = approval_by_category(df, "Credit_History")
        fig = go.Figure(go.Bar(x=g.Credit_History, y=g.approval_rate, text=g.approval_rate.map("{:.0%}".format),
                               marker_color=[GOOD if v == "1.0" else CRITICAL if v == "0.0" else ORIGINAL for v in g.Credit_History]))
        fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.05]))
        show(style_fig(fig, 330, "Approval rate by credit history"))
    with c2:
        fig = go.Figure()
        for o in ("Y", "N"):
            d = df[df.Loan_Status == o]
            fig.add_box(y=np.log1p(d.ApplicantIncome + d.CoapplicantIncome), name="Approved" if o == "Y" else "Rejected",
                        marker_color=OUTCOME_COLORS[o])
        fig.update_layout(showlegend=False, yaxis_title="log(1 + household income)")
        show(style_fig(fig, 330, "Household income by outcome"))
    bullets(["Credit history is the dominant signal; income alone separates outcomes weakly.",
             f"Imbalance: {fmt_pct(ov['approval_rate'])} approvals → accuracy is misleading.",
             "Quality issues: missing values in 7 columns, heavy-tailed incomes, '3+' stored as text."])


def s5():
    head(5, "Data cleaning", "Pipeline B – every statistic learned on training data only")
    X_train = split_data()[0]
    cl = DataCleaner().fit(X_train)
    steps = build_cleaning_report(X_train, cl)
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(pd.DataFrame([{"Operation": s.name, "Transformation": s.transformation, "Affected": f"{s.affected} {s.unit}"}
                                   for s in steps]), hide_index=True, width="stretch", height=380)
    with c2:
        after = cl.transform(X_train)
        fig = go.Figure()
        fig.add_box(y=X_train.LoanAmount, name="Before", marker_color=ORIGINAL)
        fig.add_box(y=after.LoanAmount, name="After", marker_color=CLEANED)
        fig.update_layout(showlegend=False)
        show(style_fig(fig, 380, "LoanAmount: before vs after"))


def s6():
    head(6, "Financial feature engineering", f"{len(FEATURE_CATALOG)} documented features – no target used")
    c1, c2 = st.columns([1, 1])
    with c1:
        bullets([
            "<b>Income:</b> household income, income shares, log transforms, income terciles.",
            "<b>Loan:</b> loan-to-income, amortised monthly installment, term bands.",
            "<b>Credit risk:</b> installment-to-income (DTI proxy), coverage ratio, residual income per household member, burden bands.",
            "<b>Interactions:</b> credit history × affordability, income × loan, credit × property area.",
        ])
    with c2:
        if need_bench():
            c = next(c for c in bench["configurations"] if c["config_id"] == "cleaned__random_forest")
            imp = pd.DataFrame(c["shap_importance"]).head(10).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=model_color("random_forest")))
            show(style_fig(fig, 380, "Top-10 mean |SHAP| – Random Forest (cleaned)"))


def s7():
    head(7, "Four machine-learning algorithms", "Different inductive biases competing on the same data")
    cols = st.columns(4)
    for col, k in zip(cols, MODEL_KEYS):
        s = MODEL_SPECS[k]
        with col:
            st.markdown(f'<div class="li-card li-accent" style="--accent:{s.color}"><div class="li-kpi-label">{s.family}</div>'
                        f'<div class="li-kpi-value" style="font-size:1.35rem">{s.name}</div>'
                        f'<div class="li-kpi-note" style="font-size:.88rem;line-height:1.5">{s.description}</div>'
                        f'<div class="li-kpi-note" style="color:{GOOD}">＋ {s.strengths[0]}</div>'
                        f'<div class="li-kpi-note" style="color:{CRITICAL}">− {s.limitations[0]}</div></div>',
                        unsafe_allow_html=True)


def s8():
    head(8, "Experimental methodology", "A fair, leakage-free comparison")
    workflow([("Fixed split", "Stratified 80/20 on Loan_ID, persisted"),
              ("Pipeline A", "Impute + one-hot (+ scale for linear)"),
              ("Pipeline B", "Clean → engineer → encode → select"),
              ("4 × 2 configs", "Same hyperparameters across A and B"),
              ("Repeated CV", "5 folds × 3 repeats, identical folds"),
              ("Test once", "123 held-out applications")])
    st.write("")
    bullets([
        "<b>Leakage prevention:</b> every learned step (imputers, caps, bins, scalers, encoders, correlation filter) "
        "lives inside the scikit-learn pipeline and is refit on each training fold.",
        "<b>Class imbalance:</b> class weights / scale_pos_weight, stratified folds, class-aware metrics.",
        "<b>Metrics:</b> accuracy, precision, recall, F1, macro F1, ROC-AUC, log loss, Brier, false approval & "
        "false rejection rates, training time, CV mean ± std.",
        "<b>Selection:</b> CV score − λ·std on training folds; the test set never picks the winner.",
    ])


def s9():
    head(9, "Results before cleaning", "Pipeline A – original data, minimal necessary preprocessing")
    results_slide("original")


def s10():
    head(10, "Results after cleaning", "Pipeline B – cleaned and engineered data")
    results_slide("cleaned")


def s11():
    head(11, "Comparative analysis", f"Cleaning effect on cross-validated {label(metric)}")
    if not need_bench():
        return
    imp = improvement_table(bench, [metric], "cv")
    pc = paired_cv_differences(bench, metric).set_index("algorithm")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure()
        for v, color in (("before", ORIGINAL), ("after", CLEANED)):
            fig.add_bar(x=imp.model, y=imp[f"{metric}_{v}"], name="Original" if v == "before" else "Cleaned", marker_color=color,
                        text=imp[f"{metric}_{v}"].map("{:.3f}".format), textposition="outside")
        fig.update_layout(barmode="group", yaxis=dict(range=[0.5, 0.8]))
        show(style_fig(fig, 380, f"CV {label(metric)} – before vs after"))
    with c2:
        for _, r in imp.iterrows():
            t = pc.loc[r.algorithm]
            color = GOOD if r[f"{metric}_improvement"] > 0 else CRITICAL
            st.markdown(f"<div style='font-size:1.05rem;margin:6px 0'><b>{r.model}</b>: "
                        f"<span style='color:{color};font-weight:700'>{fmt_signed(r[f'{metric}_improvement'])}</span> "
                        f"<span style='color:{INK_2}'>({int(t.folds_improved)}/{int(t.n_folds)} folds, t = {t.corrected_t:.2f})</span></div>",
                        unsafe_allow_html=True)
        mi = sel["most_improved"]
        callout(f"<b>Most improved:</b> {mi['model']} ({fmt_signed(mi['improvement'])}).<br>"
                f"<b>Best overall:</b> {sel['best']['model']} · {DATASET_LABELS[sel['best']['dataset']]}.<br>"
                "Corrected |t| &lt; 2 → the cleaning effect is within cross-validation noise on 491 training rows.")


def s12():
    head(12, "Best model", "Automatically selected – and explained")
    if not need_bench():
        return
    b = sel["best"]
    c = next(c for c in bench["configurations"] if c["config_id"] == b["config_id"])
    kpi_row([("Winner", b["model"], DATASET_LABELS[b["dataset"]], model_color(b["algorithm"])),
             (f"CV {label(metric)}", fmt_num(b[f"cv_{metric}"]), f"± {fmt_num(b[f'cv_{metric}_std'])}"),
             ("Test ROC-AUC", fmt_num(b["roc_auc"]), "held-out"),
             ("False approval rate", fmt_pct(b["false_approval_rate"]), "test", CRITICAL)])
    c1, c2 = st.columns([1, 1])
    with c1:
        st.write("")
        for r in sel["reasons"]:
            st.markdown(f"- {r}")
    with c2:
        imp = pd.DataFrame(c["shap_importance"]).head(10).iloc[::-1]
        if not imp.empty:
            fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=model_color(b["algorithm"])))
            show(style_fig(fig, 360, "What the winner relies on (mean |SHAP|)"))


def s13():
    head(13, "Live loan application demo", "A real prediction from the deployed model")
    app = application_form("jury")
    if app is not None:
        st.session_state["jury_app"] = app
    if "jury_app" in st.session_state:
        render_prediction(st.session_state["jury_app"], compact=True)


def s14():
    head(14, "Conclusion & future work")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Main findings")
        items = []
        if sel:
            imp = improvement_table(bench, [metric], "cv")
            n_pos = int((imp[f"{metric}_improvement"] > 0).sum())
            items += [
                f"Cleaning + feature engineering improved CV {label(metric)} for <b>{n_pos} of 4</b> algorithms; "
                f"gains are modest (mean {fmt_signed(imp[f'{metric}_improvement'].mean())}) and within CV noise.",
                f"Best model: <b>{sel['best']['model']}</b> on {DATASET_LABELS[sel['best']['dataset']]}; the top "
                "configurations are statistically close.",
            ]
            rule = next((bl for bl in bench["baselines"] if "Credit_History" in bl["name"]), None)
            if rule:
                items.append(f"Honest benchmark: the rule ‘approve iff credit history = 1’ reaches test macro F1 "
                             f"<b>{rule['metrics']['macro_f1']:.3f}</b> vs <b>{sel['best']['macro_f1']:.3f}</b> for the "
                             "selected model – ML adds little beyond this one flag on 614 rows.")
        items += ["Credit history dominates the signal – the algorithm matters less than the data.",
                  "Every prediction is explainable, audited per group and routed to human review."]
        bullets(items)
    with c2:
        st.markdown("#### Limitations → future work")
        bullets(["614 rows → collect more data; nested CV for hyperparameter search.",
                 "No debts, credit score or interest rate → enrich features with bureau data.",
                 "Label = past decision → train on repayment outcomes to reduce inherited bias.",
                 "Calibrate tree models (isotonic) and choose thresholds on validation data from business costs.",
                 "Monitor drift and fairness in production; incremental updates with Passive Aggressive."])


SLIDES = [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14]
TITLES = ["Introduction", "Objectives", "Dataset", "Data exploration", "Data cleaning", "Feature engineering",
          "Four algorithms", "Methodology", "Results – before", "Results – after", "Comparative analysis",
          "Best model", "Live demo", "Conclusion"]
NOTES = [
    "Open with the business problem: speed, consistency and auditability of credit decisions. Stress decision SUPPORT.",
    "State the research question explicitly – everything that follows answers it with measured evidence.",
    "Emphasise that the data is real and small (614 rows): this shapes every methodological choice.",
    "Point at the credit-history chart: it explains why all models land in a narrow performance band.",
    "Explain that no row is dropped and that every statistic is learned on training data only – leakage control.",
    "Pick one feature (installment-to-income) and explain its financial meaning: the DTI ratio underwriters use.",
    "Contrast batch learners with the online Passive Aggressive learner, and trees with linear models.",
    "Same split, same folds, same hyperparameters: the only difference between A and B is the data preparation.",
    "Read the false approvals/rejections columns – they are what a bank actually cares about.",
    "Compare with the previous slide; note which models moved and which did not.",
    "Be honest: the effect is small relative to CV variance. Small, real gains are a valid scientific result.",
    "Explain the stability-adjusted selection and why the test set never picks the winner.",
    "Use a preset (e.g. 'Poor credit history') and walk through the explanation chart.",
    "Close with limitations and the human-in-the-loop principle.",
]

if "slide" not in st.session_state:
    st.session_state.slide = 0


def go_to(i: int) -> None:
    st.session_state.slide = max(0, min(len(SLIDES) - 1, i))


n = st.session_state.slide
nav1, nav2, nav3, nav4 = st.columns([1, 5, 1, 2], vertical_alignment="center")
nav1.button("◀ Previous", on_click=go_to, args=(n - 1,), disabled=n == 0, width="stretch")
with nav2:
    st.progress((n + 1) / len(SLIDES), text=f"{n + 1} / {len(SLIDES)} · {TITLES[n]}")
nav3.button("Next ▶", on_click=go_to, args=(n + 1,), disabled=n == len(SLIDES) - 1, width="stretch", type="primary")
with nav4:
    jump = st.selectbox("Jump", range(len(SLIDES)), index=n, format_func=lambda i: f"{i + 1}. {TITLES[i]}",
                        label_visibility="collapsed", key=f"jump_{n}")
    if jump != n:
        go_to(jump)
        st.rerun()

with st.container(key=f"slide_{n}"):
    SLIDES[n]()

with st.expander("🗒️ Speaker notes"):
    st.markdown(NOTES[n])
