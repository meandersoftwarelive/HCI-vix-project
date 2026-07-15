# Loan Approval Predictor — Project Documentation

A machine learning project that predicts whether a loan application should be **approved** or **declined** based on customer profile and credit information. Built as part of the **Home Credit Indonesia Virtual Internship Experience (VIX)**.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Dataset](#dataset)
4. [Project Structure](#project-structure)
5. [Machine Learning Workflow](#machine-learning-workflow)
6. [Feature Engineering](#feature-engineering)
7. [Models Evaluated](#models-evaluated)
8. [Final Model](#final-model)
9. [Model Performance](#model-performance)
10. [Streamlit Web App](#streamlit-web-app)
11. [Tech Stack](#tech-stack)
12. [Key Insights](#key-insights)
13. [How to Run](#how-to-run)
14. [Future Improvements](#future-improvements)

---

## Project Overview

| Item | Details |
|------|---------|
| **Project name** | Loan Approval Predictor |
| **Type** | Binary classification (supervised learning) |
| **Domain** | Credit risk / loan default prediction |
| **Company context** | Home Credit Indonesia |
| **Output** | Trained ML model + interactive Streamlit app |
| **Original notebook** | `HCI_VIX.ipynb` |
| **Live demo** | `streamlit/app.py` |

This project uses historical loan application data to train a classifier that estimates whether a customer is likely to **default on a loan** (`TARGET = 1`) or **repay successfully** (`TARGET = 0`). The deployed app translates model predictions into user-friendly **Approved** or **Declined** decisions.

---

## Business Problem

Home Credit Indonesia provides accessible credit services. A major risk for the company is **loan default** — customers who fail to repay their loans. High default rates lead to:

- Financial losses
- Increased bad debt
- Reduced profitability

### Goals

- **Reduce losses** by identifying high-risk applicants before approval
- **Support loan decisions** — accept low-risk customers and flag high-risk ones
- **Understand customer profiles** associated with default behavior

### Why Machine Learning?

Traditional manual credit review does not scale well across thousands of applications. Machine learning can:

- Learn patterns from **307,511+ historical records**
- Score new applicants in **real time**
- Combine demographic, employment, income, and external credit signals into one prediction

---

## Dataset

| Property | Value |
|----------|-------|
| **Source** | [Rakamin — Home Credit Indonesia VIX](https://www.rakamin.com/virtual-internship-experience/data-scientist-home-credit-indonesia) |
| **File** | `application_train.csv` |
| **Rows** | 307,511 loan applications |
| **Columns** | 122 features |
| **Target variable** | `TARGET` — `0` = repaid on time, `1` = payment difficulties / default |
| **Default rate** | ~9% of customers |

The dataset includes demographic data, employment history, income, loan amount, contract type, and external credit bureau scores (`EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`).

---

## Project Structure

```
HCI-vix-project/
├── HCI_VIX.ipynb              # Full ML pipeline (EDA, training, evaluation)
├── README.md                  # Original project README
├── PROJECT_DOCUMENTATION.md   # This file
└── streamlit/
    ├── app.py                 # Streamlit prediction UI
    ├── logistic_regression_model.joblib   # Saved trained model
    ├── requirements.txt       # Python dependencies
    └── README.md              # Streamlit setup instructions
```

---

## Machine Learning Workflow

The end-to-end ML pipeline follows these stages:

```
Raw Data → Data Cleaning → EDA → Feature Selection → Encoding → Scaling
    → Train/Test Split → Handle Imbalance → Model Training → Evaluation → Deployment
```

### 1. Data Cleaning

- Handled **missing values** across 122 columns
- Removed invalid records (e.g., employment years > 1000)
- Converted date-based fields into usable numeric features:
  - `AGE` from `DAYS_BIRTH`
  - `YEAR_EMPLOYED` from `DAYS_EMPLOYED`
  - `YEAR_REGISTRATION`, `YEAR_ID_PUBLISH`, `MONTH_LAST_PHONE_CHANGE`

### 2. Exploratory Data Analysis (EDA)

- Analyzed class distribution (~91% good payers vs ~9% defaulters)
- Used statistical tests to find features correlated with default:
  - **Chi-square test** for categorical variables
  - **ANOVA** for numerical variables
- Visualized distributions by target class (count plots, box plots, KDE plots)

### 3. Feature Selection

From 122 original columns, the most predictive features were selected through statistical significance and domain relevance. The final model uses **10 input features**:

| Feature | Description |
|---------|-------------|
| `NAME_EDUCATION_TYPE` | Education level (encoded 0–3) |
| `CODE_GENDER` | Gender (0 = Female, 1 = Male) |
| `NAME_CONTRACT_TYPE` | Loan type (0 = Cash loans, 1 = Revolving loans) |
| `EXT_SOURCE_3` | External credit score 3 (0.0–1.0) |
| `EXT_SOURCE_2` | External credit score 2 (0.0–1.0) |
| `YEAR_EMPLOYED` | Years of employment |
| `AGE` | Customer age |
| `YEAR_ID_PUBLISH` | Years since last ID/card issuance |
| `AMT_CREDIT` | Requested loan amount |
| `AMT_INCOME_TOTAL` | Total income |

### 4. Train / Test Split

- **80% training**, **20% testing**
- `random_state=123` for reproducibility

### 5. Handling Class Imbalance

The dataset is imbalanced (~9% defaults). **RandomUnderSampler** from `imbalanced-learn` was applied on the training set to balance classes before training.

### 6. Feature Scaling

**RobustScaler** was used to scale numerical features. It is robust to outliers, which is important for income and credit amount fields.

### 7. Model Training & Comparison

Three algorithms were tested:

| Algorithm | Library |
|-----------|---------|
| Logistic Regression | scikit-learn |
| Random Forest | scikit-learn |
| XGBoost | xgboost |

Hyperparameter tuning (GridSearchCV) was performed on Logistic Regression.

### 8. Model Persistence

The best model was saved with **joblib**:

```python
joblib.dump(logr_model, 'logistic_regression_model.joblib')
```

---

## Feature Engineering

### Label Encoding (Categorical → Numeric)

| Feature | Mapping |
|---------|---------|
| **Education** | Lower secondary = 0, Secondary/special = 1, Incomplete higher = 2, Higher education = 3 |
| **Gender** | Female / F = 0, Male / M = 1 |
| **Contract type** | Cash loans = 0, Revolving loans = 1 |

### Target Variable

| Original | Mapped label | Meaning |
|----------|--------------|---------|
| 0 | Good | Customer repaid on time |
| 1 | Default | Customer had payment difficulties |

In the Streamlit app, predictions are shown as:
- **Approved** when prediction = 0
- **Declined** when prediction = 1

---

## Models Evaluated

All models were trained with the same preprocessing (RobustScaler + RandomUnderSampler) and evaluated on the same test set (~49,079 samples).

| Model | Accuracy | AUC (ROC) |
|-------|----------|-----------|
| Logistic Regression (tuned) | **87%** | **72.64%** |
| Random Forest (tuned) | 86% | 72.95% |
| XGBoost (tuned) | 68% | 73.64% |

**Logistic Regression** was selected as the final model because it achieved the best accuracy (87%) with competitive AUC and is simpler to interpret and deploy.

---

## Final Model

### Algorithm

**Logistic Regression** (binary classifier)

### Hyperparameters

```python
LogisticRegression(
    random_state=123,
    solver='saga',
    class_weight={0: 7, 1: 3},
    C=0.001
)
```

| Parameter | Purpose |
|-----------|---------|
| `solver='saga'` | Optimizer suited for large datasets |
| `class_weight={0: 7, 1: 3}` | Penalizes misclassification of the minority (default) class |
| `C=0.001` | Strong regularization to reduce overfitting |

### Saved Artifact

- **File:** `streamlit/logistic_regression_model.joblib`
- **Format:** joblib pickle (scikit-learn `LogisticRegression` object)

---

## Model Performance

Final evaluation on the **20% test set**:

| Metric | Class 0 (Good) | Class 1 (Default) |
|--------|----------------|-------------------|
| Precision | 0.92 | 0.27 |
| Recall | 0.93 | 0.25 |
| F1-score | 0.93 | 0.26 |
| **Overall accuracy** | **87%** | |
| **AUC-ROC** | **72.64%** | |

The model performs well at identifying good payers (high precision/recall for class 0). Performance on the minority default class is lower, which is typical for imbalanced credit datasets — the model is conservative about flagging defaults.

### Feature Importance (Logistic Regression coefficients)

Most influential features for predicting default include external credit scores (`EXT_SOURCE_2`, `EXT_SOURCE_3`), employment length, age, education level, and loan amount.

---

## Streamlit Web App

The trained model is deployed as an interactive web application using **Streamlit**.

### What the app does

1. Collects user input through a form (demographics + credit profile)
2. Encodes categorical inputs to numeric values
3. Builds a feature vector matching the 10 model inputs
4. Runs prediction through the saved Logistic Regression model
5. Displays **Approved** (green) or **Declined** (red)

### Input fields

**Demographic information**
- Name, age, gender, education, years employed, total income

**Credit & application information**
- Contract type, years since last card issuance, loan amount, external credit scores (1–3)

### App flow

```
User fills form → Click "Predict" → Features encoded → Model inference → Result displayed
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python |
| **Data analysis** | pandas, NumPy |
| **Visualization** | matplotlib, seaborn |
| **Machine learning** | scikit-learn, imbalanced-learn, XGBoost |
| **Model saving** | joblib |
| **Web deployment** | Streamlit |
| **Development** | Jupyter Notebook |

### Streamlit dependencies (`requirements.txt`)

```
streamlit
numpy
pandas
joblib
scikit-learn
```

---

## Key Insights

From EDA and modeling:

1. **~9% default rate** across the dataset
2. Customers more likely to default tend to be:
   - Male
   - Lower education level ("Lower secondary")
   - Age 25–40
   - Employed 1–5 years
   - Applying for **Cash loans**
3. **External credit scores** (`EXT_SOURCE_2`, `EXT_SOURCE_3`) are among the strongest predictors
4. Class imbalance must be handled — without undersampling, models bias toward predicting "good payer"

---

## How to Run

### Prerequisites

- Python 3.8+
- Git (optional, for cloning)

### Setup & launch

```powershell
cd "HCI-vix-project\streamlit"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`).

### Retrain the model (optional)

1. Download `application_train.csv` from the [Rakamin VIX dataset](https://www.rakamin.com/virtual-internship-experience/data-scientist-home-credit-indonesia)
2. Place it in the project root
3. Run all cells in `HCI_VIX.ipynb`
4. The notebook saves a new `logistic_regression_model.joblib`

---

## Future Improvements

1. **Credit scorecard** — use Information Value (IV) and Weight of Evidence (WoE) for interpretable scoring
2. **Save the scaler** — persist the fitted `RobustScaler` alongside the model for consistent inference
3. **Probability output** — show approval probability, not just binary Approved/Declined
4. **Handle all education categories** — map "Academic degree" in the Streamlit dropdown
5. **Deeper credit analysis** — incorporate bureau history, social circle defaults, and regional factors
6. **Model monitoring** — track prediction drift and retrain periodically on new data
7. **API deployment** — expose the model via FastAPI or Flask for integration with other systems

---

## References

- **Dataset:** [Rakamin — Home Credit Indonesia VIX](https://www.rakamin.com/virtual-internship-experience/data-scientist-home-credit-indonesia)
- **Original repository:** [faizns/HCI-vix-project](https://github.com/faizns/HCI-vix-project)
- **Presentation:** [Canva deck](https://www.canva.com/design/DAFsyNotg5E/RKJjuTM0nGTpKF7CuaAcWg/view)

---

*Documentation generated for the Loan Approval Predictor project — Home Credit Indonesia VIX, March 2023 (updated August 2023).*
