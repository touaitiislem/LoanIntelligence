"""Page 5 – Model training center."""
import math

import pandas as pd
import streamlit as st

from src.config import CV_FOLDS, CV_REPEATS, DATASET_LABELS, DATASET_VERSIONS, DEFAULT_ANNUAL_INTEREST_RATE, LOG_PATH
from src.feature_engineering import FEATURE_GROUPS
from src.model_selection import save_best_model, select_best
from src.models import MODEL_KEYS, MODEL_SPECS
from src.training import run_benchmark
from utils.app_state import benchmark, selection_settings
from utils.visualization import callout, page_header, section

page_header("Model training center", "Configure and launch experiments",
            "Choose algorithms, dataset versions and hyperparameters. Every run is cross-validated on the training "
            "split, evaluated on the same held-out test split and logged to the experiment history.")

c1, c2, c3 = st.columns([2, 2, 1])
algos = c1.multiselect("Algorithms", MODEL_KEYS, default=MODEL_KEYS, format_func=lambda k: MODEL_SPECS[k].name)
versions = c2.multiselect("Dataset versions", DATASET_VERSIONS, default=DATASET_VERSIONS, format_func=DATASET_LABELS.get)
mode = c3.radio("Run type", ["Custom experiment", "Official benchmark"],
                help="Official benchmark replaces the results used by the Competition, Best Model and Presentation pages "
                     "(all 4 algorithms × 2 versions required).")

section("Hyperparameters")
params: dict[str, dict] = {}
tabs = st.tabs([MODEL_SPECS[k].name for k in algos] or ["–"])
for tab, key in zip(tabs, algos):
    spec = MODEL_SPECS[key]
    with tab:
        st.caption(spec.description)
        p = {}
        cols = st.columns(3)
        for i, (name, ps) in enumerate(spec.params.items()):
            w = cols[i % 3]
            k = f"hp_{key}_{name}"
            if ps.kind == "bool":
                p[name] = w.toggle(name, value=ps.default, help=ps.help, key=k)
            elif ps.kind == "choice":
                p[name] = w.selectbox(name, ps.options, index=ps.options.index(ps.default), help=ps.help, key=k)
            elif ps.kind == "int":
                p[name] = w.slider(name, int(ps.low), int(ps.high), int(ps.default), int(ps.step), help=ps.help, key=k)
            elif ps.log:
                exps = [round(v, 6) for v in [10 ** (e / 4) for e in range(int(4 * math.log10(ps.low)), int(4 * math.log10(ps.high)) + 1)]]
                default = min(exps, key=lambda v: abs(v - ps.default))
                p[name] = w.select_slider(name, exps, value=default, help=ps.help, key=k)
            else:
                p[name] = w.slider(name, float(ps.low), float(ps.high), float(ps.default), float(ps.step), help=ps.help, key=k)
        params[key] = p

section("Pipeline B options & validation")
o1, o2, o3, o4 = st.columns(4)
rate = o1.slider("Assumed interest rate", 0.0, 0.2, DEFAULT_ANNUAL_INTEREST_RATE, 0.005, format="%.3f")
groups = o2.multiselect("Feature groups", FEATURE_GROUPS, default=FEATURE_GROUPS)
corr = o3.slider("Correlation filter |r| >", 0.80, 1.0, 0.95, 0.01)
drop_prot = o4.toggle("Exclude Gender/Married (B)", value=True)
v1, v2 = st.columns(2)
folds = v1.slider("CV folds", 3, 10, CV_FOLDS)
repeats = v2.slider("CV repeats", 1, 5, CV_REPEATS)
cleaned_options = {"annual_rate": rate, "groups": tuple(groups) or ("Income",), "corr_threshold": corr,
                   "drop_protected": drop_prot}

n_cfg = len(algos) * len(versions)
official = mode == "Official benchmark"
can_run = n_cfg > 0 and (not official or (len(algos) == 4 and len(versions) == 2))
if official and not can_run:
    st.warning("The official benchmark requires all four algorithms and both dataset versions.")
callout(f"This run trains <b>{n_cfg}</b> configuration(s) × {folds * repeats} CV fits each. "
        "Typical duration: 15–30 s per configuration.")

if st.button(f"🚀 Launch {mode.lower()}", type="primary", disabled=not can_run):
    bar = st.progress(0.0, text="Starting…")
    log_box = st.empty()
    lines: list[str] = []

    def progress(frac: float, msg: str) -> None:
        bar.progress(min(frac, 1.0), text=msg)
        lines.append(msg)
        log_box.code("\n".join(lines[-20:]), language="text")

    with st.status("Training in progress…", expanded=True) as status:
        try:
            result = run_benchmark(algos, versions, params, cleaned_options, progress,
                                   run_type="benchmark" if official else "custom", cv_folds=folds, cv_repeats=repeats)
        except Exception as e:  # surface any training error in the UI
            status.update(label="Training failed", state="error")
            st.exception(e)
            st.stop()
        status.update(label="Training complete", state="complete")
    st.session_state["last_run"] = result
    if official:
        metric, weight = selection_settings()
        sel = select_best(result, metric, weight)
        meta = save_best_model(result, sel)
        st.cache_data.clear()
        st.success(f"Official benchmark updated. Best model: **{meta['algorithm_name']}** on "
                   f"**{DATASET_LABELS[meta['dataset_version']]}** (saved for prediction).")

run = st.session_state.get("last_run")
if run:
    section("Results of the last run", f"Run ID {run['run_id']}")
    rows = []
    for c in run["configurations"]:
        m, cv = c["metrics"], c["cv"]
        rows.append({"model": c["algorithm_name"], "dataset": DATASET_LABELS[c["dataset_version"]],
                     "test F1": m["f1"], "test macro F1": m["macro_f1"], "test ROC-AUC": m["roc_auc"],
                     "CV macro F1": cv["mean"]["macro_f1"], "CV std": cv["std"]["macro_f1"],
                     "false approval rate": m["false_approval_rate"], "fit time (s)": m["train_time"],
                     "experiment": c["experiment_id"]})
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch", hide_index=True)

with st.expander("Training log file (last 40 lines)"):
    if LOG_PATH.exists():
        st.code("".join(LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines(True)[-40:]), language="text")
    else:
        st.caption("No log yet.")

bench = benchmark()
if bench:
    st.caption(f"Current official benchmark: run {bench['run_id']} · {bench['created_at']}")
