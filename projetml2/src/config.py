"""Central configuration: paths, schema, experimental constants and documented assumptions."""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "loan_prediction.csv"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_PATH = PROCESSED_DIR / "train_test_split.json"
MODELS_DIR = ROOT_DIR / "models" / "saved_models"
RESULTS_DIR = ROOT_DIR / "models" / "results"
BENCHMARK_PATH = RESULTS_DIR / "benchmark.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
BEST_MODEL_META_PATH = RESULTS_DIR / "best_model.json"
EXPERIMENT_DB_PATH = RESULTS_DIR / "experiments.db"
LOG_PATH = RESULTS_DIR / "training.log"

for _d in (PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- dataset
DATASET_NAME = "Loan Prediction (Dream Housing Finance) – Kaggle / Analytics Vidhya"
DATASET_SOURCE = (
    "Analytics Vidhya / Kaggle 'Loan Prediction' practice dataset (training file, 614 rows); "
    "copy obtained from the public GitHub mirror "
    "github.com/shrikant-temburwar/Loan-Prediction-Dataset (train.csv)"
)

ID_COL = "Loan_ID"
TARGET_COL = "Loan_Status"
TARGET_POSITIVE = "Y"  # positive class = Approved

CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]
# Credit_History is stored as 1.0/0.0 but is a categorical flag.
FLAG_COLS = ["Credit_History"]
NUMERIC_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS + FLAG_COLS
REQUIRED_COLS = FEATURE_COLS  # columns needed for prediction (Loan_ID optional)

ALLOWED_CATEGORIES = {
    "Gender": ["Male", "Female"],
    "Married": ["Yes", "No"],
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["Yes", "No"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
}

FEATURE_DESCRIPTIONS = {
    "Loan_ID": "Unique application identifier – not predictive, excluded from modelling.",
    "Gender": "Applicant gender (Male/Female). Protected attribute – used only for fairness auditing in the cleaned pipeline.",
    "Married": "Applicant marital status (Yes/No). Protected under many credit regulations (e.g. US ECOA) – audited, excluded from the cleaned pipeline.",
    "Dependents": "Number of dependents (0, 1, 2, 3+). Indicates household obligations.",
    "Education": "Graduate / Not Graduate. Proxy for earnings stability.",
    "Self_Employed": "Whether the applicant is self-employed. Self-employment income is typically more volatile.",
    "ApplicantIncome": "Applicant monthly income (dataset currency units).",
    "CoapplicantIncome": "Co-applicant monthly income (0 when there is no co-applicant income).",
    "LoanAmount": "Requested loan amount, in thousands of currency units.",
    "Loan_Amount_Term": "Loan duration in months (typically 360 = 30 years).",
    "Credit_History": "1 = credit history meets lender guidelines, 0 = does not. Known before the decision.",
    "Property_Area": "Location of the property: Urban, Semiurban or Rural.",
    "Loan_Status": "TARGET – historical decision: Y = approved, N = rejected.",
}

# Attributes considered protected / sensitive for the responsible-AI audit.
PROTECTED_ATTRIBUTES = ["Gender", "Married"]
FAIRNESS_GROUP_COLS = ["Gender", "Married", "Education", "Self_Employed", "Property_Area", "Dependents"]

# --------------------------------------------------------------------------- experiment
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 3
DATASET_VERSIONS = ["original", "cleaned"]
DATASET_LABELS = {"original": "A · Original data", "cleaned": "B · Cleaned + engineered"}

# --------------------------------------------------------------------------- financial assumptions
# The dataset contains no interest rate. Installment estimates use an assumed
# annual rate; it is a documented, user-configurable assumption, not data.
DEFAULT_ANNUAL_INTEREST_RATE = 0.09
LOAN_AMOUNT_UNIT = 1000  # LoanAmount is expressed in thousands
# Installment-to-income above this share is commonly treated as a high debt burden
# (front-end ratio guidance in mortgage underwriting is ~28–36 %, back-end ~36–43 %).
HIGH_BURDEN_THRESHOLD = 0.40
MODERATE_BURDEN_THRESHOLD = 0.28
