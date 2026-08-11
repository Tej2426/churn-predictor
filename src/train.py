"""
Train, evaluate, and save the churn model.

MODEL CHOICE: Logistic Regression is the model actually deployed, not a
tree ensemble. A Histogram Gradient Boosting model is trained alongside
it purely as a comparison point (see the eval report) - it scores
somewhat better on raw metrics, as ensembles usually do, but a linear
model's coefficients give an exact, honest, per-customer explanation
("this customer's risk is +0.4 from month-to-month contract, -0.1 from
long tenure") computed directly from the model's own weights - no
separate explainability library, no approximation. For a churn model
whose entire point is telling a retention team WHY a customer is at
risk, that tradeoff favors the interpretable model even at a small
accuracy cost. The comparison numbers are recorded so that tradeoff is
a measured decision, not an assumption.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_features_and_target

MODEL_PATH = Path("models/churn_model.joblib")
REPORT_PATH = Path("models/eval_report.json")
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def evaluate(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def main():
    X, y = load_features_and_target()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()

    logreg_pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    logreg_pipeline.fit(X_train, y_train)
    logreg_metrics = evaluate(logreg_pipeline, X_test, y_test)

    # Comparison model only - not deployed, not saved. See module docstring.
    hgb_pipeline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("classifier", HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    hgb_pipeline.fit(X_train, y_train)
    hgb_metrics = evaluate(hgb_pipeline, X_test, y_test)

    report = {
        "deployed_model": "logistic_regression",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "churn_rate": float(y.mean()),
        "models": {
            "logistic_regression": logreg_metrics,
            "hist_gradient_boosting": hgb_metrics,
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg_pipeline, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2))

    print(f"Deployed model: Logistic Regression -> {MODEL_PATH}")
    for name, metrics in report["models"].items():
        print(f"\n{name}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}")


if __name__ == "__main__":
    main()
