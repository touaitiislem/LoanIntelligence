"""The four competing algorithms: registry, hyperparameter schemas and documentation."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

# PassiveAggressiveClassifier is required by the project specification. scikit-learn
# 1.8+ flags it as deprecated; silence only that specific warning.
warnings.filterwarnings("ignore", message=".*PassiveAggressiveClassifier is deprecated.*", category=FutureWarning)

try:  # deprecated in scikit-learn 1.8, removed in 1.10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        from sklearn.linear_model import PassiveAggressiveClassifier

    _HAS_PA = True
except ImportError:  # pragma: no cover - depends on installed scikit-learn
    _HAS_PA = False


@dataclass
class ParamSpec:
    """Describes one tunable hyperparameter for the training-centre UI."""

    kind: str  # "int" | "float" | "choice" | "bool"
    default: Any
    low: float | None = None
    high: float | None = None
    step: float | None = None
    options: list | None = None
    log: bool = False
    help: str = ""


@dataclass
class ModelSpec:
    key: str
    name: str
    family: str
    needs_scaling: bool
    probability_kind: str
    params: dict[str, ParamSpec]
    description: str
    strengths: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    color: str = "#4C8DFF"


MODEL_SPECS: dict[str, ModelSpec] = {
    "xgboost": ModelSpec(
        key="xgboost",
        name="XGBoost",
        family="Gradient-boosted trees",
        needs_scaling=False,
        probability_kind="score",
        color="#338ced",
        params={
            "n_estimators": ParamSpec("int", 300, 50, 1000, 50, help="Number of boosting rounds."),
            "max_depth": ParamSpec("int", 3, 1, 10, 1, help="Maximum tree depth – controls interaction order."),
            "learning_rate": ParamSpec("float", 0.05, 0.005, 0.5, 0.005, help="Shrinkage applied to each tree."),
            "subsample": ParamSpec("float", 0.8, 0.5, 1.0, 0.05, help="Row sampling per tree."),
            "colsample_bytree": ParamSpec("float", 0.8, 0.3, 1.0, 0.05, help="Feature sampling per tree."),
            "min_child_weight": ParamSpec("float", 3.0, 0.5, 20.0, 0.5, help="Minimum hessian per leaf – regularisation."),
            "reg_lambda": ParamSpec("float", 1.0, 0.0, 20.0, 0.5, help="L2 regularisation on leaf weights."),
            "balance_classes": ParamSpec("bool", True, help="Re-weight classes with scale_pos_weight = n_neg / n_pos."),
        },
        description=(
            "Sequentially builds shallow decision trees, each correcting the residual errors of the previous ones "
            "(gradient boosting with second-order optimisation and regularisation). Captures non-linear "
            "relationships and interactions between income, loan size and credit history."
        ),
        strengths=[
            "Captures non-linearities and interactions automatically",
            "Strong regularisation (depth, shrinkage, L2, subsampling)",
            "Exact tree SHAP explanations",
        ],
        limitations=[
            "Many hyperparameters; overfits easily on 491 training rows",
            "Raw scores are not calibrated probabilities",
            "Less transparent than a linear scorecard",
        ],
    ),
    "passive_aggressive": ModelSpec(
        key="passive_aggressive",
        name="Passive Aggressive",
        family="Online linear (margin-based)",
        needs_scaling=True,
        probability_kind="calibrated",
        color="#e76624",
        params={
            "C": ParamSpec("float", 0.01, 0.0001, 10.0, None, log=True, help="Aggressiveness: maximum step size per update."),
            "max_iter": ParamSpec("int", 1000, 100, 5000, 100, help="Passes over the training data."),
            "loss": ParamSpec("choice", "hinge", options=["hinge", "squared_hinge"], help="hinge = PA-I, squared_hinge = PA-II."),
            "calibration_cv": ParamSpec("int", 3, 2, 10, 1, help="Folds used for Platt (sigmoid) probability calibration."),
            "balance_classes": ParamSpec("bool", True, help="class_weight='balanced'."),
        },
        description=(
            "An online learner: it processes examples one at a time. When an example is classified correctly with "
            "enough margin it stays PASSIVE (no update); otherwise it makes the smallest AGGRESSIVE weight change "
            "that fixes the error, capped by C. Unlike batch learners it never optimises a global objective over "
            "all data at once, so it can be updated incrementally (partial_fit) as new applications arrive."
        ),
        strengths=[
            "Incremental learning – model can be updated with new loans without full retraining",
            "Very fast, tiny memory footprint",
            "Linear, therefore inspectable coefficients",
        ],
        limitations=[
            "No native predict_proba – probabilities here come from sigmoid calibration (cross-validated)",
            "Sensitive to feature scaling and to sample order",
            "Linear decision boundary only",
            "Deprecated in scikit-learn 1.8 (equivalent SGDClassifier formulation available)",
        ],
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        name="Random Forest",
        family="Bagged decision trees",
        needs_scaling=False,
        probability_kind="score",
        color="#00a888",
        params={
            "n_estimators": ParamSpec("int", 400, 50, 1500, 50, help="Number of trees."),
            "max_depth": ParamSpec("int", 6, 2, 30, 1, help="Maximum depth of each tree."),
            "min_samples_leaf": ParamSpec("int", 5, 1, 30, 1, help="Minimum samples per leaf – smooths predictions."),
            "max_features": ParamSpec("choice", "sqrt", options=["sqrt", "log2", "0.5", "1.0"], help="Features considered per split."),
            "balance_classes": ParamSpec("bool", True, help="class_weight='balanced_subsample'."),
        },
        description=(
            "Averages many decorrelated decision trees, each trained on a bootstrap sample with random feature "
            "subsets. Captures complex interactions while variance is reduced by averaging."
        ),
        strengths=[
            "Robust to outliers and to unscaled features",
            "Few critical hyperparameters, hard to badly overfit",
            "Impurity / permutation importances and tree SHAP",
        ],
        limitations=[
            "Vote fractions are not calibrated probabilities",
            "Large model, slower prediction than linear models",
            "Impurity importance is biased toward high-cardinality features",
        ],
    ),
    "logistic_regression": ModelSpec(
        key="logistic_regression",
        name="Logistic Regression",
        family="Linear probabilistic baseline",
        needs_scaling=True,
        probability_kind="probability",
        color="#d28e05",
        params={
            "C": ParamSpec("float", 1.0, 0.001, 100.0, None, log=True, help="Inverse regularisation strength."),
            "l1_ratio": ParamSpec("float", 0.0, 0.0, 1.0, 0.1, help="0 = L2 (ridge), 1 = L1 (lasso), between = elastic-net."),
            "max_iter": ParamSpec("int", 2000, 100, 10000, 100, help="Solver iterations."),
            "balance_classes": ParamSpec("bool", True, help="class_weight='balanced'."),
        },
        description=(
            "Models the log-odds of approval as a weighted sum of applicant features: "
            "P(approve) = 1 / (1 + e^-(β₀ + Σβᵢxᵢ)). Each coefficient is the change in log-odds per standard "
            "deviation of a (scaled) feature – the classic credit-scorecard model."
        ),
        strengths=[
            "Fully interpretable coefficients (scorecard-style)",
            "Outputs probabilities directly from a likelihood model",
            "Stable on small datasets",
        ],
        limitations=[
            "Linear in the features – needs engineered features for non-linear effects",
            "Sensitive to scaling and collinearity",
            "Class re-weighting shifts the probabilities away from the base rate",
        ],
    ),
}

MODEL_KEYS = list(MODEL_SPECS)


def default_params(key: str) -> dict[str, Any]:
    return {k: p.default for k, p in MODEL_SPECS[key].params.items()}


def _pos_weight(y) -> float:
    y = np.asarray(y)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    return float(neg / pos) if pos else 1.0


def _passive_aggressive(C: float, max_iter: int, loss: str, class_weight):
    if _HAS_PA:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return PassiveAggressiveClassifier(
                C=C, max_iter=max_iter, loss=loss, class_weight=class_weight,
                random_state=RANDOM_STATE, tol=1e-4, average=True,
            )
    from sklearn.linear_model import SGDClassifier  # pragma: no cover

    return SGDClassifier(  # pragma: no cover - documented equivalent formulation
        loss="hinge", penalty=None, learning_rate="pa1" if loss == "hinge" else "pa2", eta0=C,
        max_iter=max_iter, class_weight=class_weight, random_state=RANDOM_STATE, average=True,
    )


def build_estimator(key: str, params: dict[str, Any] | None = None, y_train=None):
    """Instantiate an (unfitted) estimator with the given hyperparameters."""
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{key}'. Choose from {MODEL_KEYS}")
    p = {**default_params(key), **(params or {})}
    balance = bool(p.pop("balance_classes", True))

    if key == "xgboost":
        spw = _pos_weight(y_train) if (balance and y_train is not None) else 1.0
        return XGBClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]), subsample=float(p["subsample"]),
            colsample_bytree=float(p["colsample_bytree"]), min_child_weight=float(p["min_child_weight"]),
            reg_lambda=float(p["reg_lambda"]), scale_pos_weight=spw, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=1, tree_method="hist",
        )
    if key == "passive_aggressive":
        base = _passive_aggressive(float(p["C"]), int(p["max_iter"]), p["loss"], "balanced" if balance else None)
        return CalibratedClassifierCV(base, method="sigmoid", cv=int(p["calibration_cv"]))
    if key == "random_forest":
        mf = p["max_features"]
        mf = float(mf) if mf not in ("sqrt", "log2") else mf
        return RandomForestClassifier(
            n_estimators=int(p["n_estimators"]), max_depth=int(p["max_depth"]),
            min_samples_leaf=int(p["min_samples_leaf"]), max_features=mf,
            class_weight="balanced_subsample" if balance else None,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    # logistic regression
    l1 = float(p["l1_ratio"])
    return LogisticRegression(
        C=float(p["C"]), l1_ratio=l1, solver="saga" if l1 > 0 else "lbfgs",
        max_iter=int(p["max_iter"]), class_weight="balanced" if balance else None,
        random_state=RANDOM_STATE,
    )


PROBABILITY_LABELS = {
    "probability": "Model probability (logistic likelihood; class-weighted, not externally calibrated)",
    "calibrated": "Calibrated probability (Platt/sigmoid scaling, cross-validated)",
    "score": "Approval score (uncalibrated model output, 0–1) – not a probability",
}
