import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from typing import Tuple

from .config import RAW_DATA_PATH, CLEAN_DATA_PATH, TARGET_COL, ID_COL, RANDOM_STATE, TEST_SIZE


def load_raw_data(path: str = None) -> pd.DataFrame:
    """Load raw churn data from CSV."""
    csv_path = path or RAW_DATA_PATH
    df = pd.read_csv(csv_path)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning:
    - Drop ID column.
    - Fix TotalCharges type (specific to Telco dataset).
    - Map Churn Yes/No to 1/0.
    - Strip whitespace in string columns.
    """
    df = df.copy()

    # Strip whitespace from string columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Drop ID column if present
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    # Fix TotalCharges to numeric if present (Kaggle Telco dataset). [web:1]
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Map target to 0/1 if still string
    if df[TARGET_COL].dtype == "object":
        df[TARGET_COL] = df[TARGET_COL].map({"No": 0, "Yes": 1})

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple missing-value handling:
    - Numeric: median imputation.
    - Categorical: most frequent.
    """
    df = df.copy()

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "bool"]).columns.tolist()

    # Remove target from feature lists
    if TARGET_COL in num_cols:
        num_cols.remove(TARGET_COL)
    if TARGET_COL in cat_cols:
        cat_cols.remove(TARGET_COL)

    # Numeric imputation
    if num_cols:
        num_imputer = SimpleImputer(strategy="median")
        df[num_cols] = num_imputer.fit_transform(df[num_cols])

    # Categorical imputation
    if cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    return df


def save_clean_data(df: pd.DataFrame, path: str = None) -> None:
    """Save cleaned dataframe to CSV."""
    save_path = path or CLEAN_DATA_PATH
    df.to_csv(save_path, index=False)


def load_clean_data(path: str = None) -> pd.DataFrame:
    """Load cleaned data if already saved."""
    csv_path = path or CLEAN_DATA_PATH
    return pd.read_csv(csv_path)


def train_test_split_clean(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train-test split on the cleaned dataframe."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def run_full_cleaning_pipeline() -> None:
    """End-to-end: load raw, clean, impute, and save."""
    df_raw = load_raw_data()
    df_clean = basic_cleaning(df_raw)
    df_clean = handle_missing_values(df_clean)
    save_clean_data(df_clean)


if __name__ == "__main__":
    run_full_cleaning_pipeline()
