"""Page 1 – Executive overview."""
import plotly.graph_objects as go
import streamlit as st

from src.comparison import improvement_table
from src.config import DATASET_LABELS, DATASET_NAME
from src.data_analysis import overview
from utils.app_state import benchmark, raw_data, selection, selection_settings
from utils.helpers import fmt_num, fmt_pct, fmt_signed
from utils.metrics import label
from utils.visualization import (
    CRITICAL, GOOD, INK_2, YELLOW, callout, disclaimer, kpi_row, page_header, section, show, style_fig, workflow,
)

page_header(
    "Executive overview",
    "From raw financial data to intelligent decisions",
    "Measuring how much data cleaning and financial feature engineering improve machine-learning loan approval "
    "prediction – and which of four algorithms gives the most reliable predictions.",
)

df = raw_data()
ov = overview(df)
bench = benchmark()
sel = selection()
metric, _ = selection_settings()

kpi_row([
    ("Applications", f"{ov['n_rows']:,}", DATASET_NAME.split("–")[0].strip()),
    ("Input features", f"{ov['n_features']}", f"{ov['n_numeric']} numeric · {ov['n_categorical']} categorical"),
    ("Missing values", f"{ov['missing_cells']}", f"{ov['rows_with_missing']} rows affected ({ov['rows_with_missing'] / ov['n_rows']:.0%})", YELLOW),
    ("Approval rate", fmt_pct(ov["approval_rate"]), "historical decisions (Y)", GOOD),
    ("Rejection rate", fmt_pct(ov["rejection_rate"]), "historical decisions (N)", CRITICAL),
])
st.write("")

if sel:
    b = sel["best"]
    imp = improvement_table(bench, [metric], source="cv")
    mean_imp = imp[f"{metric}_improvement"].mean() if not imp.empty else float("nan")
    kpi_row([
        ("Best model", b["model"], DATASET_LABELS[b["dataset"]]),
        (f"CV {label(metric)}", fmt_num(b[f"cv_{metric}"]), f"± {fmt_num(b[f'cv_{metric}_std'])} over 15 folds"),
        (f"Test {label(metric)}", fmt_num(b[metric]), f"ROC-AUC {fmt_num(b['roc_auc'])} · held-out 123 rows"),
        ("Avg. cleaning effect", fmt_signed(mean_imp), f"mean CV Δ {label(metric)} across 4 algorithms",
         GOOD if mean_imp > 0 else CRITICAL),
    ])
else:
    st.info("Run the benchmark in **Model Training Center** to populate model KPIs.")

section("ML workflow", "Two independent pipelines, identical split and folds, four algorithms → eight configurations.")
workflow([
    ("Raw data", "614 historical applications, 13 columns"),
    ("Stratified split", "80 % train / 20 % test, fixed on Loan_ID"),
    ("Pipeline A", "Minimal preprocessing of original columns"),
    ("Pipeline B", "Cleaning, financial features, selection"),
    ("4 algorithms × 2", "XGBoost · Passive Aggressive · Random Forest · Logistic Regression"),
    ("Evaluation", "Repeated CV + held-out test, error costs"),
    ("Selection", "Stability-adjusted CV score"),
    ("Decision support", "Explained predictions + human review"),
])

if bench:
    section("Results at a glance", f"Cross-validated {label(metric)} – before (grey) vs after (blue) cleaning.")
    c1, c2 = st.columns([3, 2])
    with c1:
        lb = sel["ranking"]
        fig = go.Figure()
        for v, color in (("original", "#7b8494"), ("cleaned", "#338ced")):
            d = lb[lb.dataset == v].sort_values("model")
            fig.add_bar(
                x=d["model"], y=d[f"cv_{metric}"], name=DATASET_LABELS[v], marker_color=color,
                error_y=dict(type="data", array=d[f"cv_{metric}_std"], color=INK_2, thickness=1),
                hovertemplate="%{x}<br>%{y:.3f}<extra>" + DATASET_LABELS[v] + "</extra>",
            )
        lo = float((lb[f"cv_{metric}"] - lb[f"cv_{metric}_std"]).min())
        fig.update_layout(barmode="group", yaxis=dict(range=[max(0, lo - 0.05), 1], title=f"CV {label(metric)}"))
        show(style_fig(fig, 360))
    with c2:
        mi = sel["most_improved"]
        callout(
            f"<b>Scientific question.</b> Does preprocessing matter more than the algorithm?<br><br>"
            f"<b>Winner:</b> {b['model']} on {DATASET_LABELS[b['dataset']]}.<br>"
            f"<b>Most improved by cleaning:</b> {mi['model']} ({fmt_signed(mi['improvement'])} CV {label(metric)}).<br>"
            f"<b>Best before cleaning:</b> {sel['best_before']['model']} · "
            f"<b>after:</b> {sel['best_after']['model']}.<br><br>"
            "Error bars show one CV standard deviation: differences smaller than the bars are not reliable evidence.",
        )
disclaimer()
