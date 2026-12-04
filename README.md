# Assignment 14 – Ethical AI: Fairness and Explainability

**Credit Card Default Prediction with Fairlearn, SHAP and LIME**

Student: Meryulis Zambrano | Diploma in Business Intelligence Analyst (BIA) – Willis College
Course: Introduction to AI – Lesson 14

---

## Project Overview

This project trains a logistic regression model that predicts whether a credit card client will **default** next month, and evaluates it beyond accuracy:

- **Fairness:** does the model treat men and women (and age groups) equally? Measured with **Fairlearn**.
- **Mitigation:** can group-specific thresholds (**ThresholdOptimizer**) reduce the gaps?
- **Explainability:** which features drive the predictions, globally and for one client? Explained with **SHAP** and **LIME**.

## Dataset

| | |
|---|---|
| Name | Default of Credit Card Clients (Yeh & Lien, 2009) |
| Source | UCI Machine Learning Repository (id 350); loaded from a Hugging Face copy, with UCI and OpenML as fallbacks |
| Size | 30,000 clients (Taiwan, April–September 2005), 23 features; balanced to equal numbers of men and women before training |
| Target | `default`: 1 = did not pay next month (about 22% of clients) |
| Sensitive attribute | `SEX` (male / female); age group as an extra check |

## Methodology

1. **Preprocessing:** official UCI column names; undocumented `EDUCATION` and `MARRIAGE` codes grouped into "other"; dataset **balanced 50/50 between men and women** (undersampling, as shown in class); one-hot encoding; `SEX` **excluded from the model inputs** and kept only for the fairness analysis
2. **Split, scale, balance:** stratified 80/20 split; `StandardScaler` fitted on training data; SMOTE on the training set only
3. **Model:** scikit-learn `LogisticRegression`; accuracy, classification report and confusion matrix
4. **Fairness:** Fairlearn `MetricFrame` (accuracy, selection rate, false positive rate, true positive rate, count) by sex and by age group; bar plots; demographic parity and equalized odds differences
5. **Mitigation:** Fairlearn `ThresholdOptimizer` (equalized odds, balanced accuracy objective); before/after comparison
6. **Explainability:** SHAP summary plots (bar and beeswarm) and a waterfall plot; LIME explanation (HTML, chart and table) for the same client
7. **Model saving:** model and scaler saved with joblib

## Repository Contents

| File | Description |
|---|---|
| `Assignment_14_Ethical_AI.ipynb` | Colab notebook with code, comments, charts and outputs |
| `Assignment_14_Report.pdf` | Report (3 pages) |
| `README.md` | Project overview and setup instructions |

## Setup and How to Run

1. Open `Assignment_14_Ethical_AI.ipynb` in **Google Colab** (or Jupyter).
2. Select **Runtime → Run all**. No GPU is needed.
   - The first cell installs `fairlearn`, `shap`, `lime`, `imbalanced-learn` and `ucimlrepo`.
   - The dataset downloads automatically (Hugging Face, then UCI, then OpenML if a source is down). Without internet, upload `UCI_Credit_Card.csv` to the Colab Files panel.
3. Full run time: a few minutes.

**Requirements:** Python 3, pandas, NumPy, scikit-learn, imbalanced-learn, Fairlearn, SHAP, LIME, Matplotlib.

## Ethical Note

Sex is not used as a model input, but excluding it does not guarantee fairness, because other features can be correlated with it. For that reason, fairness is measured explicitly for every group. The model is meant to **support** credit decisions, not replace human review.

## Technologies

Python · Google Colab · pandas · NumPy · scikit-learn · imbalanced-learn · Fairlearn · SHAP · LIME · Matplotlib · Git/GitHub

---

*AI tools (Claude) were used to support code development, code review, visualizations and report writing.*
