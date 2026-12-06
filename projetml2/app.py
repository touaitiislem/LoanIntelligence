"""LoanIntelligence – Streamlit entry point.  Run:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="LoanIntelligence · Credit Risk ML Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.visualization import BLUE, INK_2, inject_css  # noqa: E402

inject_css()

PAGES = {
    "Platform": [
        st.Page("pages/1_Overview.py", title="Executive Overview", icon="🏠", default=True),
        st.Page("pages/2_Data_Exploration.py", title="Data Exploration", icon="🔎"),
        st.Page("pages/3_Data_Cleaning.py", title="Data Cleaning Lab", icon="🧹"),
        st.Page("pages/4_Feature_Engineering.py", title="Feature Engineering Studio", icon="🧮"),
    ],
    "Machine Learning": [
        st.Page("pages/5_Model_Training.py", title="Model Training Center", icon="⚙️"),
        st.Page("pages/6_Model_Competition.py", title="ML Competition Arena", icon="🏆"),
        st.Page("pages/7_Best_Model.py", title="Best Model Intelligence", icon="🧠"),
        st.Page("pages/12_Responsible_AI.py", title="Responsible AI & Fairness", icon="⚖️"),
    ],
    "Decision Support": [
        st.Page("pages/8_Loan_Prediction.py", title="Loan Approval Prediction", icon="📝"),
        st.Page("pages/9_Batch_Prediction.py", title="Batch Prediction", icon="📦"),
        st.Page("pages/10_Experiment_History.py", title="Experiment History", icon="🗂️"),
    ],
    "Jury Mode": [
        st.Page("pages/11_Interactive_Presentation.py", title="Interactive Presentation", icon="🎤"),
    ],
}

with st.sidebar:
    st.markdown(
        f"""<div style="padding:4px 4px 14px 4px">
        <div style="font-size:1.25rem;font-weight:800;letter-spacing:-.02em">🏦 Loan<span style="color:{BLUE}">Intelligence</span></div>
        <div style="color:{INK_2};font-size:.78rem;margin-top:2px">Credit-risk ML experimentation platform</div></div>""",
        unsafe_allow_html=True,
    )

nav = st.navigation(PAGES, position="sidebar")

with st.sidebar:
    st.markdown(
        f'<div style="color:{INK_2};font-size:.72rem;margin-top:18px;line-height:1.5">'
        "Decision support only – predictions are not credit decisions and require human review.</div>",
        unsafe_allow_html=True,
    )

nav.run()
