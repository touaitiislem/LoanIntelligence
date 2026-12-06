"""Responsible-AI audit: error rates per applicant group."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_GROUP_SIZE = 15  # below this, rates are flagged as statistically unreliable


def group_metrics(y_true, y_pred, groups: pd.Series) -> pd.DataFrame:
    """Per-group outcome and error rates for the approval decision."""
    df = pd.DataFrame({
        "y": np.asarray(y_true),
        "p": np.asarray(y_pred),
        "g": pd.Series(groups).astype(object).fillna("Unknown").astype(str).values,
    })
    rows = []
    for g, d in df.groupby("g"):
        tp = int(((d.p == 1) & (d.y == 1)).sum())
        tn = int(((d.p == 0) & (d.y == 0)).sum())
        fp = int(((d.p == 1) & (d.y == 0)).sum())
        fn = int(((d.p == 0) & (d.y == 1)).sum())
        rows.append({
            "group": g,
            "n": len(d),
            "actual_approval_rate": d.y.mean(),
            "predicted_approval_rate": d.p.mean(),
            "accuracy": (tp + tn) / len(d),
            "false_approval_rate": fp / (fp + tn) if (fp + tn) else np.nan,
            "false_rejection_rate": fn / (fn + tp) if (fn + tp) else np.nan,
            "reliable": len(d) >= MIN_GROUP_SIZE and (fp + tn) >= 5 and (fn + tp) >= 5,
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def disparity_summary(gm: pd.DataFrame) -> dict[str, float]:
    """Max-min gaps across groups (only groups flagged reliable)."""
    r = gm[gm["reliable"]]
    if len(r) < 2:
        return {"demographic_parity_gap": np.nan, "false_approval_gap": np.nan, "false_rejection_gap": np.nan,
                "disparate_impact_ratio": np.nan}
    par = r["predicted_approval_rate"]
    return {
        "demographic_parity_gap": float(par.max() - par.min()),
        "false_approval_gap": float(r["false_approval_rate"].max() - r["false_approval_rate"].min()),
        "false_rejection_gap": float(r["false_rejection_rate"].max() - r["false_rejection_rate"].min()),
        "disparate_impact_ratio": float(par.min() / par.max()) if par.max() > 0 else np.nan,
    }
