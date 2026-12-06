"""Reusable loan-application form and prediction display (prediction page + jury demo slide)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATASET_LABELS, DATASET_VERSIONS, PROTECTED_ATTRIBUTES
from src.explainability import local_explanation
from src.models import MODEL_KEYS, MODEL_SPECS, PROBABILITY_LABELS
from src.prediction import REVIEW_BAND, applicant_indicators, benchmark_model_path, predict_frame
from utils.app_state import best_model, pipeline, split_data
from utils.helpers import fmt_pct
from utils.visualization import (
    CRITICAL, GOOD, INK_2, SERIOUS, WARNING, callout, esc, result_card, show, style_fig,
)

TERMS = [12, 36, 60, 84, 120, 180, 240, 300, 360, 480]
CREDIT = {"Meets guidelines (1)": 1.0, "Does not meet guidelines (0)": 0.0, "Unknown / not reported": np.nan}
UNSPEC = "Prefer not to say"

PRESETS = {
    "Custom": None,
    "Strong applicant": dict(Gender="Male", Married="Yes", Dependents="1", Education="Graduate", Self_Employed="No",
                             ApplicantIncome=6500, CoapplicantIncome=2000, LoanAmount=140, Loan_Amount_Term=360,
                             credit="Meets guidelines (1)", Property_Area="Semiurban"),
    "Poor credit history": dict(Gender="Female", Married="No", Dependents="0", Education="Graduate", Self_Employed="No",
                                ApplicantIncome=5000, CoapplicantIncome=0, LoanAmount=120, Loan_Amount_Term=360,
                                credit="Does not meet guidelines (0)", Property_Area="Urban"),
    "Stretched affordability": dict(Gender="Male", Married="Yes", Dependents="3+", Education="Not Graduate",
                                    Self_Employed="Yes", ApplicantIncome=2200, CoapplicantIncome=0, LoanAmount=350,
                                    Loan_Amount_Term=180, credit="Unknown / not reported", Property_Area="Rural"),
}


def application_form(key: str = "app") -> pd.DataFrame | None:
    """Render the application form; returns a one-row raw-schema DataFrame on submit."""
    preset_name = st.selectbox("Load a sample profile", list(PRESETS), key=f"{key}_preset")
    p = PRESETS[preset_name] or PRESETS["Strong applicant"]
    with st.form(f"{key}_form", border=True):
        st.markdown("**Applicant**")
        c1, c2, c3, c4, c5 = st.columns(5)
        dependents = c1.selectbox("Dependents", ["0", "1", "2", "3+"], index=["0", "1", "2", "3+"].index(p["Dependents"]))
        education = c2.selectbox("Education", ["Graduate", "Not Graduate"], index=["Graduate", "Not Graduate"].index(p["Education"]))
        self_emp = c3.selectbox("Self-employed", ["No", "Yes"], index=["No", "Yes"].index(p["Self_Employed"]))
        gender = c4.selectbox("Gender", ["Male", "Female", UNSPEC], index=["Male", "Female", UNSPEC].index(p["Gender"]),
                              help="Protected attribute. Not used by cleaned-data models; used by original-data models only.")
        married = c5.selectbox("Married", ["Yes", "No", UNSPEC], index=["Yes", "No", UNSPEC].index(p["Married"]),
                               help="Protected attribute. Not used by cleaned-data models; used by original-data models only.")
        st.markdown("**Finances & loan**")
        c1, c2, c3, c4 = st.columns(4)
        app_inc = c1.number_input("Applicant monthly income", 0, 100_000, int(p["ApplicantIncome"]), 100)
        co_inc = c2.number_input("Co-applicant monthly income", 0, 50_000, int(p["CoapplicantIncome"]), 100)
        loan = c3.number_input("Loan amount (thousands)", 1, 1000, int(p["LoanAmount"]), 5)
        term = c4.selectbox("Loan term (months)", TERMS, index=TERMS.index(p["Loan_Amount_Term"]))
        c1, c2 = st.columns(2)
        credit = c1.selectbox("Credit history", list(CREDIT), index=list(CREDIT).index(p["credit"]))
        area = c2.selectbox("Property area", ["Urban", "Semiurban", "Rural"], index=["Urban", "Semiurban", "Rural"].index(p["Property_Area"]))
        submitted = st.form_submit_button("Analyse application", type="primary", width="stretch")
    if not submitted:
        return None
    if app_inc + co_inc == 0:
        st.error("Household income cannot be zero.")
        return None
    return pd.DataFrame([{
        "Loan_ID": "LIVE-APPLICATION", "Gender": None if gender == UNSPEC else gender,
        "Married": None if married == UNSPEC else married, "Dependents": dependents, "Education": education,
        "Self_Employed": self_emp, "ApplicantIncome": float(app_inc), "CoapplicantIncome": float(co_inc),
        "LoanAmount": float(loan), "Loan_Amount_Term": float(term), "Credit_History": CREDIT[credit], "Property_Area": area,
    }])


def _contribution_chart(expl: pd.DataFrame, title: str) -> go.Figure:
    d = expl.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=d.contribution, y=d.source, orientation="h",
                           marker_color=[GOOD if v > 0 else CRITICAL for v in d.contribution],
                           hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    fig.add_vline(x=0, line_color=INK_2, line_width=1)
    fig.update_layout(xaxis_title="contribution (← rejection · approval →)")
    return style_fig(fig, 380, title)


def render_prediction(app: pd.DataFrame, compact: bool = False) -> None:
    """Full analysis of one application with the deployed model + comparisons."""
    pipe, meta = best_model()
    if pipe is None:
        st.warning("No deployed model. Run the official benchmark first.")
        return
    algo = meta["algorithm"]
    res = predict_frame(pipe, app, algo).iloc[0]
    ind = applicant_indicators(app).iloc[0]
    score = res.get("approval_score")
    risk = ind["RuleRiskTier"]
    risk_color = {"Low": GOOD, "Medium": WARNING, "High": CRITICAL}.get(risk, INK_2)
    borderline = score is not None and REVIEW_BAND[0] <= score <= REVIEW_BAND[1]

    review = ("Mandatory human review – borderline model score" if borderline else
              "Mandatory human review – approval despite high rule-based risk" if (res.prediction == "Approved" and risk == "High")
              else "Standard human review recommended")
    extra = (
        f'<div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap">'
        f'<span class="li-badge" style="color:{risk_color};border-color:{risk_color}">Rule-based risk: {esc(risk)}</span>'
        f'<span class="li-badge" style="color:{SERIOUS if "Mandatory" in review else INK_2}">{esc(review)}</span>'
        f'<span class="li-badge">Trained on {esc(DATASET_LABELS[meta["dataset_version"]])}</span></div>'
    )
    c1, c2 = st.columns([1, 1] if not compact else [1, 1])
    with c1:
        result_card(res.prediction, score, PROBABILITY_LABELS[MODEL_SPECS[algo].probability_kind], meta["algorithm_name"], extra)
        st.write("")
        k1, k2 = st.columns(2)
        k3, k4 = st.columns(2)
        k1.metric("Household income", f"{ind.TotalIncome:,.0f}")
        k2.metric("Est. installment", f"{ind.MonthlyInstallment:,.0f}", help="Amortised at the assumed 9 % annual rate.")
        k3.metric("Installment / income", fmt_pct(ind.InstallmentToIncome),
                  help="≤28 % comfortable · 28–40 % moderate · >40 % high burden")
        k4.metric("Loan / annual income", f"{ind.LoanToIncome:.2f}×")
    with c2:
        X_train = split_data()[0]
        bg = X_train.sample(100, random_state=42)
        try:
            expl = local_explanation(pipe, app, bg)
        except Exception:
            expl = None
        if expl is None or expl.empty:
            st.info("Local explanation unavailable for this model.")
        else:
            show(_contribution_chart(expl, "What drove this prediction"), key=f"expl_{compact}")
            st.caption("SHAP contributions in the model's margin space, grouped by source feature. "
                       "They describe the model's reasoning, not causal effects.")

    if compact:
        return
    st.markdown("#### Original vs cleaned data – all eight configurations")
    rows = []
    for key in MODEL_KEYS:
        for v in DATASET_VERSIONS:
            path = benchmark_model_path(v, key)
            if not path.exists():
                continue
            r = predict_frame(pipeline(str(path)), app, key).iloc[0]
            rows.append({"model": MODEL_SPECS[key].name, "dataset": DATASET_LABELS[v], "prediction": r.prediction,
                         "approval score": r.get("approval_score"), "score type": MODEL_SPECS[key].probability_kind,
                         "uses Gender/Married": v == "original"})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"approval score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)})
        agree = (df.prediction == res.prediction).mean()
        callout(f"<b>{agree:.0%}</b> of the eight configurations agree with the deployed model. Disagreement between "
                "models is itself a signal that the application deserves careful human review.")
    if app[PROTECTED_ATTRIBUTES].notna().any(axis=None):
        st.caption("Gender and marital status were entered. Only original-data models use them; the cleaned pipeline "
                   "excludes them by design.")
