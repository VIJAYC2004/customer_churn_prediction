import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import TARGET_COL


def build_preprocessor(df_sample: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
    - One-hot encodes categorical features.
    - Scales numeric features.
    Uses df_sample (any cleaned dataframe) to infer column types.
    """
    num_cols = df_sample.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df_sample.select_dtypes(include=["object", "bool"]).columns.tolist()

    # Remove target from feature lists
    if TARGET_COL in num_cols:
        num_cols.remove(TARGET_COL)
    if TARGET_COL in cat_cols:
        cat_cols.remove(TARGET_COL)

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )
    return preprocessor
