"""Page 8 – Loan approval prediction."""
import streamlit as st

from utils.app_state import best_model
from utils.prediction_ui import application_form, render_prediction
from utils.visualization import disclaimer, page_header

page_header("Loan approval prediction", "Analyse a loan application",
            "Enter the applicant's information. The deployed model estimates the likely outcome based on historical "
            "decisions, explains its reasoning and flags when human review is mandatory.")

_, meta = best_model()
if meta:
    st.caption(f"Deployed model: **{meta['algorithm_name']}** trained on **{meta['dataset_version']}** data "
               f"(benchmark {meta['benchmark_run_id']}).")

app = application_form("predict")
if app is not None:
    st.session_state["last_application"] = app
if "last_application" in st.session_state:
    render_prediction(st.session_state["last_application"])
disclaimer()
