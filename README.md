# Customer Churn Prediction (Telecom)

## Objective
Predict whether a telecom customer is likely to churn (leave the service) using historical demographic and usage data.

## Dataset
- Example: Telco Customer Churn dataset (IBM) from Kaggle. [web:1]
- Each row is a customer, columns describe services, tenure, charges, and a `Churn` label.

## Project Steps
1. Data collection and loading.
2. Exploratory Data Analysis (EDA).
3. Data cleaning: missing values, outliers, type fixes.
4. Feature engineering and encoding.
5. Model training: Logistic Regression and Random Forest. [web:10][web:24]
6. Evaluation: accuracy, precision, recall, F1, ROC-AUC. [web:7][web:10]
7. Interpretation: key churn drivers.

## Structure
- `data/` – raw and processed data.
- `notebooks/` – EDA and modeling notebooks.
- `src/` – reusable Python modules (preprocessing, training, evaluation, inference).
- `models/` – saved model artifacts.
- `reports/` – figures and EDA summary.
- `scripts/` – command-line scripts to run training, evaluation, and demo predictions.

## Quick start

```bash
# create environment and install dependencies
pip install -r requirements.txt

# run data cleaning + training
python scripts/run_training.py

# evaluate models
python scripts/run_evaluation.py

# test prediction for sample customers
python scripts/predict_example.py
