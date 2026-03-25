import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Create directories if they don't exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    os.makedirs(p, exist_ok=True)

# File paths
RAW_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"   # put original CSV here [web:1]
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "churn_clean.csv"

# Target and basic columns
TARGET_COL = "Churn"  # 0/1 after cleaning
ID_COL = "customerID"  # from Kaggle Telco dataset [web:1]

RANDOM_STATE = 42
TEST_SIZE = 0.2
