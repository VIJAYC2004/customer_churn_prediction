import joblib
import pandas as pd
from typing import List, Dict, Union

from .config import MODELS_DIR


def load_model(model_name: str = "random_forest"):
    """
    Load a trained model pipeline (preprocessing + classifier).
    Default: random_forest.
    """
    path_map = {
        "random_forest": MODELS_DIR / "random_forest.pkl",
        "logistic_regression": MODELS_DIR / "logistic_regression.pkl",
    }
    model_path = path_map[model_name]
    model = joblib.load(model_path)
    return model


def predict_churn(
    customers: Union[Dict, List[Dict]],
    model_name: str = "random_forest",
):
    """
    Predict churn probability for a single customer (dict) or list of customers.
    Returns a pandas DataFrame with probabilities.
    """
    if isinstance(customers, dict):
        customers = [customers]

    df_input = pd.DataFrame(customers)
    model = load_model(model_name)
    proba = model.predict_proba(df_input)[:, 1]
    preds = (proba >= 0.5).astype(int)

    result = df_input.copy()
    result["churn_proba"] = proba
    result["churn_pred"] = preds
    return result
