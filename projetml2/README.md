# 🏦 LoanIntelligence

**From Raw Financial Data to Intelligent Decisions: measuring the impact of data quality and feature engineering on machine-learning-based loan approval prediction.**

LoanIntelligence is an end-to-end credit-risk ML experimentation platform built with Python, scikit-learn, XGBoost, SHAP and Streamlit. It cleans and enriches historical loan applications, runs a fair competition between four algorithms on two data pipelines (8 configurations), selects the best model automatically, explains every prediction, audits fairness, and provides a built-in 14-slide jury presentation.

> ⚖️ **Decision support only.** Outputs are statistical estimates learned from 614 historical decisions. They are not credit decisions and must be reviewed by a qualified human.

---

## Research question

> How much can data cleaning and feature engineering improve ML performance in loan approval prediction, and which algorithm provides the most reliable predictions?

| | Pipeline A – Original data | Pipeline B – Cleaned + engineered |
|---|---|---|
| XGBoost | ✔ | ✔ |
| Passive Aggressive | ✔ | ✔ |
| Random Forest | ✔ | ✔ |
| Logistic Regression | ✔ | ✔ |

## Dataset

*Loan Prediction* (Dream Housing Finance) – Analytics Vidhya / Kaggle practice dataset, training file, obtained from the public GitHub mirror `shrikant-temburwar/Loan-Prediction-Dataset` (`train.csv`, 38,013 bytes) → `data/raw/loan_prediction.csv`.

* 614 applications, 11 input features + `Loan_ID` + target `Loan_Status` (Y = approved 68.7 %, N = rejected 31.3 %)
* 149 missing cells in 7 columns (Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3), no duplicates
* Type issues: `Dependents` contains the text value `3+`; `Credit_History` is a binary flag stored as float
* Units: incomes are monthly; `LoanAmount` is in thousands; `Loan_Amount_Term` is in months
* All features are known at application time; nothing is observed after the decision

## Methodology

* **One split for everything** – stratified 80/20 hold-out (491 / 123) on `Loan_ID`, `random_state=42`, persisted in `data/processed/train_test_split.json`.
* **Pipeline A** – minimal *necessary* preprocessing: median / most-frequent imputation, one-hot encoding, scaling only for the linear models. All original columns kept.
* **Pipeline B** – `DataCleaner` (type correction, domain-aware imputation, Credit_History kept as explicit *Unknown*, missing indicators, winsorisation at training 1st/99th percentiles, protected-attribute removal) → `FinancialFeatureEngineer` (24 documented features: household income, income shares, loan-to-income, amortised installment, installment-to-income, residual income per household member, burden bands, interactions …) → encoding/scaling → `CorrelationFilter` (feature selection, |r| > 0.95).
* **Leakage prevention** – every learned step is a scikit-learn transformer inside the pipeline, so it is refit on each training fold; the target is never used to build features; the test set is used once, for reporting.
* **Same conditions** – identical hyperparameters for A and B, identical CV folds (`RepeatedStratifiedKFold`, 5 × 3), class imbalance handled by class weights / `scale_pos_weight`.
* **Metrics** – accuracy, precision, recall, F1, macro F1, balanced accuracy, ROC-AUC, log loss, Brier score, false approval rate, false rejection rate, training time, CV mean ± std, bootstrap 95 % CIs, paired fold differences with the Nadeau–Bengio corrected t statistic.
* **Selection** – `CV mean(metric) − λ · CV std(metric)` (default macro F1, λ = 0.5), computed on training folds only; the user can change the metric and λ in the app.
* **Baselines** – "always approve" and "approve iff Credit_History = 1".

### Probability handling

| Model | Output shown | Why |
|---|---|---|
| Logistic Regression | model probability | likelihood model (class-weighted, not externally calibrated) |
| Passive Aggressive | calibrated probability | no native `predict_proba`; sigmoid (Platt) calibration with internal CV |
| Random Forest, XGBoost | *score* (0–1) | uncalibrated – never labelled as a probability |

## Results

Official benchmark run `benchmark-20261206-013847-3fe0` (`models/results/benchmark.json`). Ranked by CV macro F1 − 0.5·std.

| Rank | Model | Data | CV macro F1 (mean ± std) | Test accuracy | Test F1 | Test macro F1 | Test ROC-AUC | False approval rate | False rejection rate | Fit (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Logistic Regression | cleaned | 0.702 ± 0.045 | 0.772 | 0.825 | 0.750 | 0.868 | 0.237 | 0.224 | 0.15 |
| 2 | Random Forest | cleaned | 0.704 ± 0.054 | 0.837 | 0.882 | 0.810 | 0.872 | 0.263 | 0.118 | 1.12 |
| 3 | Passive Aggressive | original | 0.700 ± 0.046 | 0.862 | 0.908 | 0.815 | 0.859 | 0.421 | 0.012 | 0.05 |
| 4 | Passive Aggressive | cleaned | 0.703 ± 0.056 | 0.870 | 0.912 | 0.831 | 0.871 | 0.368 | 0.024 | 0.15 |
| 5 | Random Forest | original | 0.688 ± 0.034 | 0.829 | 0.881 | 0.789 | 0.809 | 0.368 | 0.082 | 0.96 |
| 6 | XGBoost | original | 0.684 ± 0.036 | 0.764 | 0.826 | 0.730 | 0.793 | 0.342 | 0.188 | 0.14 |
| 7 | Logistic Regression | original | 0.681 ± 0.039 | 0.829 | 0.877 | 0.799 | 0.854 | 0.289 | 0.118 | 0.04 |
| 8 | XGBoost | cleaned | 0.673 ± 0.036 | 0.789 | 0.835 | 0.770 | 0.857 | 0.184 | 0.224 | 0.28 |

Baselines (test): Always approve (majority class): accuracy 0.691, macro F1 0.409; Rule: approve iff Credit_History = 1: accuracy 0.854, macro F1 0.802

**Cleaning effect (paired CV, macro F1, cleaned − original):**

| Model | Mean Δ | Folds improved | Corrected t |
|---|---|---|---|
| Logistic Regression | +0.021 | 12/15 | 1.24 |
| Random Forest | +0.016 | 10/15 | 0.89 |
| Passive Aggressive | +0.003 | 8/15 | 0.32 |
| XGBoost | -0.011 | 7/15 | -0.61 |

**Selected model:** Logistic Regression on B · Cleaned + engineered. Held-out test: Macro F1 0.750, ROC-AUC 0.868, false approval rate 0.237, false rejection rate 0.224. Runner-up: Random Forest (B · Cleaned + engineered) at 0.678 – a gap of 0.002. This gap is smaller than one CV standard deviation, so the two are statistically close.

**Interpretation.** Cleaning and feature engineering produce small, mostly positive changes in cross-validated macro F1, but none is statistically reliable (|corrected t| < 2) on 491 training rows. Credit history carries most of the signal, which caps what any preprocessing or algorithm can add — the rule "approve iff Credit_History = 1" reaches a test macro F1 of 0.802, above the CV-selected Logistic Regression (0.750); only Passive Aggressive and the cleaned Random Forest beat it on the test split, by margins well inside their bootstrap confidence intervals. The reproducible finding is therefore: on this dataset, data quality work matters about as much as algorithm choice, and both effects are smaller than the sampling noise.

## The application

```powershell
.venv\Scripts\python -m streamlit run app.py
```

| Section | Page | What it does |
|---|---|---|
| Platform | Executive Overview | KPIs, workflow, headline result |
| | Data Exploration | filters, distributions, target, income/loan, credit history, correlations, missing values, data dictionary |
| | Data Cleaning Lab | before/after quality report, transformation log, configurable winsorisation |
| | Feature Engineering Studio | feature catalogue, configurable rate & groups, distributions, approval by quintile, mutual information, SHAP importance |
| Machine Learning | Model Training Center | choose algorithms, versions, hyperparameters, pipeline options, CV; live progress & logs |
| | ML Competition Arena | leaderboard, before/after, improvement heat-map, paired CV tests, precision–recall, ROC, calibration, confusion matrices, CV distributions, error-cost analysis, training time |
| | Best Model Intelligence | winner, reasons, strengths/limitations, SHAP beeswarm, coefficients/importances, error analysis, deploy button |
| | Responsible AI & Fairness | per-group approval / false approval / false rejection rates, disparity metrics, historical bias, limitations, human-review policy |
| Decision Support | Loan Approval Prediction | application form with presets, result card, affordability indicators, rule-based risk tier, local SHAP explanation, all-8-model comparison |
| | Batch Prediction | CSV upload with validation, scores, risk tiers, review flags, download |
| | Experiment History | SQLite-tracked experiments, filters, comparisons, details, export |
| Jury Mode | Interactive Presentation | 14 slides, previous/next, jump, progress, speaker notes, presentation mode, live demo – all numbers read from the saved benchmark |

## Reproduce

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_experiments.py            # 8 configurations, ~3 min, saves models + results
.venv\Scripts\python -m pytest                     # 39 unit tests
.venv\Scripts\python -m streamlit run app.py
```

`run_experiments.py --metric roc_auc --stability 1.0` changes the selection rule.

## Project structure

```
app.py                     Streamlit entry point (st.navigation, theme, sidebar)
run_experiments.py         CLI: benchmark + automatic selection
src/
  config.py                paths, schema, constants, documented assumptions
  data_loader.py           loading, schema validation, persisted stratified split, input coercion
  data_analysis.py         descriptive profiling & data-quality indicators
  cleaning.py              DataCleaner transformer + before/after audit report
  financial_features.py    pure financial feature functions + feature catalogue
  feature_engineering.py   FinancialFeatureEngineer + CorrelationFilter transformers
  preprocessing.py         pipeline A / pipeline B construction
  models.py                the four algorithms, hyperparameter schemas, documentation
  training.py              single configuration + full benchmark runner
  evaluation.py            metrics, curves, CV, bootstrap CIs, cost analysis
  comparison.py            leaderboard, improvement table, paired CV differences
  model_selection.py       stability-adjusted automatic selection, best-model export
  explainability.py        native importances, coefficients, SHAP (global & local)
  fairness.py              group error rates, disparity summary
  prediction.py            single / batch prediction, validation, review flags
  experiment_tracker.py    SQLite experiment tracking
utils/                     visual system, cached app state, metric metadata, prediction UI, helpers
pages/                     12 dashboard pages
tests/                     pytest suite (data, cleaning, features, models, selection, prediction, fairness, tracking)
models/saved_models/       benchmark pipelines (joblib) + best_model.joblib
models/results/            benchmark.json, best_model.json, experiments.db, training.log
```

## Assumptions & limitations

* The installment estimate assumes a **9 % annual interest rate** (configurable); the dataset has no rate.
* "Debt-to-income" is approximated by installment-to-income **for this loan only** – existing debts are not in the data.
* The label is the lender's **past decision**, not repayment behaviour; the model can reproduce historical bias.
* 123 test cases → wide confidence intervals; differences between top configurations are within CV noise.
* `PassiveAggressiveClassifier` is deprecated in scikit-learn 1.8 and removed in 1.10; `requirements.txt` pins `<1.10` and `src/models.py` falls back to the documented `SGDClassifier` equivalent if it is unavailable.
* Gender and marital status are excluded from pipeline B (configurable) and used only for the fairness audit; pipeline A keeps them because it represents the original data.
