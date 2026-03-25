import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Adjust path if needed
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "telco_customer_churn.csv"

# 1. Load data
df = pd.read_csv(RAW_DATA_PATH)
print(df.head())
print(df.info())
print(df.describe(include="all"))

# 2. Basic cleaning mirrors src/data_preprocessing.py logic
df_obj = df.select_dtypes(include=["object"]).columns
for col in df_obj:
    df[col] = df[col].astype(str).str.strip()

if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

if "Churn" in df.columns and df["Churn"].dtype == "object":
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# 3. Churn distribution
plt.figure(figsize=(4, 3))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.show()

churn_rate = df["Churn"].mean()
print(f"Overall churn rate: {churn_rate:.3f}")

# 4. Churn vs Contract
if "Contract" in df.columns:
    plt.figure(figsize=(5, 3))
    sns.countplot(x="Contract", hue="Churn", data=df)
    plt.title("Churn by Contract Type")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()

# 5. Churn vs Tenure
if "tenure" in df.columns:
    plt.figure(figsize=(5, 3))
    sns.kdeplot(data=df, x="tenure", hue="Churn", common_norm=False)
    plt.title("Tenure Distribution by Churn")
    plt.tight_layout()
    plt.show()

# 6. Churn vs MonthlyCharges
if "MonthlyCharges" in df.columns:
    plt.figure(figsize=(5, 3))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", common_norm=False)
    plt.title("Monthly Charges by Churn")
    plt.tight_layout()
    plt.show()

# 7. Correlation heatmap for numeric variables
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
plt.figure(figsize=(8, 6))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=False, cmap="coolwarm")
plt.title("Correlation Matrix (Numeric Features)")
plt.tight_layout()
plt.show()
