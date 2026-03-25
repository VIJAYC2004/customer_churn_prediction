import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from .config import CLEAN_DATA_PATH, MODELS_DIR, RANDOM_STATE
from .data_preprocessing import load_clean_data, train_test_split_clean
from .features import build_preprocessor


def train_models():
    # Load cleaned data
    df_clean = load_clean_data(CLEAN_DATA_PATH)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split_clean(df_clean)

    # Preprocessor from training data
    preprocessor = build_preprocessor(df_clean)

    # Logistic Regression pipeline [web:24]
    logreg_clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    logreg_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", logreg_clf),
        ]
    )

    # Random Forest pipeline [web:27]
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", rf_clf),
        ]
    )

    # Fit models
    logreg_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    # Save models and test split (for evaluation)
    logreg_path = MODELS_DIR / "logistic_regression.pkl"
    rf_path = MODELS_DIR / "random_forest.pkl"
    joblib.dump(logreg_pipe, logreg_path)
    joblib.dump(rf_pipe, rf_path)

    # Save test data for evaluation convenience
    joblib.dump((X_test, y_test), MODELS_DIR / "test_split.pkl")


if __name__ == "__main__":
    train_models()
