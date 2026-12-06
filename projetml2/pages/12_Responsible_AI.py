"""Responsible AI – fairness and limitations audit."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DATASET_LABELS, FAIRNESS_GROUP_COLS, PROTECTED_ATTRIBUTES
from src.fairness import MIN_GROUP_SIZE, disparity_summary, group_metrics
from src.models import MODEL_SPECS
from utils.app_state import raw_data, require_benchmark, selection
from utils.helpers import fmt_num, fmt_pct
from utils.visualization import (
    CRITICAL, GOOD, SERIOUS, callout, kpi_row, page_header, section, show, style_fig,
)

page_header("Responsible AI", "Fairness, error disparities and limitations",
            "Does the model make different kinds of mistakes for different applicant groups? Audited on the held-out "
            "test split for every configuration.")

bench = require_benchmark()
sel = selection()
ids = [c["config_id"] for c in bench["configurations"]]
default = ids.index(sel["best"]["config_id"])
c1, c2 = st.columns(2)
cfg_id = c1.selectbox("Configuration", ids, index=default,
                      format_func=lambda i: f"{MODEL_SPECS[i.split('__')[1]].name} · {DATASET_LABELS[i.split('__')[0]]}")
attr = c2.selectbox("Group attribute", FAIRNESS_GROUP_COLS)
cfg = next(c for c in bench["configurations"] if c["config_id"] == cfg_id)

tp = pd.DataFrame(cfg["test_predictions"])
groups = raw_data().set_index("Loan_ID").loc[tp.loan_id, attr].values
gm = group_metrics(tp.y_true, tp.y_pred, pd.Series(groups))
ds = disparity_summary(gm)

uses = "excluded from" if (cfg["dataset_version"] == "cleaned" and attr in PROTECTED_ATTRIBUTES
                          and cfg["pipeline_options"].get("drop_protected", True)) else "available to"
kpi_row([
    ("Demographic parity gap", fmt_num(ds["demographic_parity_gap"]), "max − min predicted approval rate"),
    ("Disparate impact ratio", fmt_num(ds["disparate_impact_ratio"]), "min / max approval rate (4/5 rule: ≥ 0.80)",
     GOOD if (ds["disparate_impact_ratio"] or 0) >= 0.8 else SERIOUS),
    ("False approval gap", fmt_num(ds["false_approval_gap"]), "between reliable groups", CRITICAL),
    ("False rejection gap", fmt_num(ds["false_rejection_gap"]), "between reliable groups", CRITICAL),
])
st.caption(f"`{attr}` is {uses} this model. Groups with fewer than {MIN_GROUP_SIZE} test cases or fewer than 5 cases "
           "per actual class are marked unreliable and excluded from the gaps.")

fig = go.Figure()
for metric_name, color in (("actual_approval_rate", "#7b8494"), ("predicted_approval_rate", "#338ced"),
                           ("false_approval_rate", CRITICAL), ("false_rejection_rate", GOOD)):
    fig.add_bar(x=gm.group, y=gm[metric_name], name=metric_name.replace("_", " "), marker_color=color,
                hovertemplate="%{x}: %{y:.1%}<extra>" + metric_name.replace("_", " ") + "</extra>")
fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", range=[0, 1.05]))
show(style_fig(fig, 400, f"Outcome and error rates by {attr} (test split, n = {len(tp)})"))
st.dataframe(gm, hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in gm.columns if "rate" in c or c == "accuracy"})

section("Historical bias in the data itself")
d = raw_data()
hist = d.assign(g=d[attr].astype(object).where(d[attr].notna(), "Unknown").astype(str)).groupby("g")["Loan_Status"].agg(
    n="size", approval_rate=lambda s: (s == "Y").mean()).reset_index()
st.dataframe(hist, hide_index=True, width="stretch")
callout("A model trained on historical decisions learns whatever patterns – including unfair ones – those decisions "
        "contain. Removing a protected attribute does not remove its <i>proxies</i> (e.g. co-applicant income is "
        "correlated with marital status). That is why the outcome is audited per group even for models that never "
        "see the attribute.", SERIOUS)

section("Limitations & human-review policy")
st.markdown(f"""
- **Small sample.** 614 applications (123 test cases). Group-level error rates have wide confidence intervals – a single
  misclassification changes a small group's rate by several points.
- **Missing financial information.** No existing debts, credit score, collateral value, employment length or interest
  rate. Installment-based features rely on an assumed {fmt_pct(0.09, 0)} rate.
- **Label = past decision, not repayment.** The model predicts what the lender *decided*, not whether the borrower
  would have repaid. It can reproduce past bias.
- **Credit history dominates.** Most of the signal comes from one binary flag; applicants without a history (often
  young people or recent immigrants) are disadvantaged by construction.
- **Scores ≠ guarantees.** Tree-model scores are uncalibrated; probabilities are estimates with uncertainty.

**Human-review policy implemented in the prediction pages**
1. Every prediction is labelled as decision support, never as a decision.
2. Scores between 0.35 and 0.65 → mandatory human review.
3. A model approval combined with a high rule-based risk tier → mandatory human review.
4. Protected attributes are never shown as reasons for a decision; the cleaned pipeline excludes Gender and marital status.
5. Rejections must be explainable to the applicant: the local explanation lists the factors behind each prediction.
""")
