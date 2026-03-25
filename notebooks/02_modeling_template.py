# 0. Imports
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

# 1. Paths and config (sync with src/config.py)
BASE_DIR = Path(__file__).resolve().parents[1]
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "churn_clean.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True, parents=True)

TARGET_COL = "Churn"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# 2. Load cleaned data
df = pd.read_csv(CLEAN_DATA_PATH)
df.head(), df.info()

# 3. Train-test split
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)
print("Churn rate train:", y_train.mean())
print("Churn rate test :", y_test.mean())

# 4. Build preprocessing (ColumnTransformer) - same idea as src/features.py
num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object", "bool"]).columns.tolist()

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)

# 5. Define models: Logistic Regression and Random Forest
logreg_clf = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

rf_clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

logreg_pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", logreg_clf),
    ]
)

rf_pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_clf),
    ]
)

# 6. Fit models
logreg_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

# 7. Evaluation helper
def evaluate_model(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"=== {model_name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(4, 3))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


# 8. Evaluate both models
evaluate_model(logreg_pipe, X_test, y_test, "Logistic Regression")
evaluate_model(rf_pipe, X_test, y_test, "Random Forest")

# 9. Compare ROC curves in a single plot (optional)
y_proba_logreg = logreg_pipe.predict_proba(X_test)[:, 1]
y_proba_rf = rf_pipe.predict_proba(X_test)[:, 1]

fpr_log, tpr_log, _ = roc_curve(y_test, y_proba_logreg)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf)

auc_log = roc_auc_score(y_test, y_proba_logreg)
auc_rf = roc_auc_score(y_test, y_proba_rf)

plt.figure(figsize=(5, 4))
plt.plot(fpr_log, tpr_log, label=f"LogReg (AUC = {auc_log:.2f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.2f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Churn Models")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# 10. Save models and test split (to be consistent with src/train.py)
joblib.dump(logreg_pipe, MODELS_DIR / "logistic_regression_notebook.pkl")
joblib.dump(rf_pipe, MODELS_DIR / "random_forest_notebook.pkl")
joblib.dump((X_test, y_test), MODELS_DIR / "test_split_notebook.pkl")
