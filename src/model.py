"""
Loads the trained pipeline and turns a raw prediction into something a
retention team can act on: not just a probability, but which factors
actually drove it, computed directly from the logistic regression's own
coefficients - no separate explainability library, because the model IS
linear, so "coefficient times the customer's (scaled) feature value" is
the exact contribution to the log-odds, not an approximation of one.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

MODEL_PATH = Path("models/churn_model.joblib")


class ChurnModel:
    def __init__(self, model_path: Path = MODEL_PATH):
        # Safe: this loads the pipeline this same project trains and
        # commits (src/train.py), not a file from an untrusted source.
        self.pipeline = joblib.load(model_path)
        self.preprocessor = self.pipeline.named_steps["preprocess"]
        self.classifier = self.pipeline.named_steps["classifier"]
        self.feature_names = self.preprocessor.get_feature_names_out()
        self.coefficients = self.classifier.coef_[0]

    def predict(self, customer: dict) -> dict:
        row = pd.DataFrame([customer])[FEATURE_COLUMNS]
        probability = float(self.pipeline.predict_proba(row)[0, 1])

        transformed = self.preprocessor.transform(row)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        contributions = transformed[0] * self.coefficients

        top_factors = self._top_factors(contributions)

        return {
            "churn_probability": probability,
            "risk_tier": self._risk_tier(probability),
            "top_factors": top_factors,
        }

    def _top_factors(self, contributions: np.ndarray, n: int = 4) -> list[dict]:
        order = np.argsort(-np.abs(contributions))[:n]
        factors = []
        for i in order:
            raw_name = self.feature_names[i]
            factors.append({
                "feature": _humanize_feature_name(raw_name),
                "direction": "increases risk" if contributions[i] > 0 else "decreases risk",
                "magnitude": float(abs(contributions[i])),
            })
        return factors

    @staticmethod
    def _risk_tier(probability: float) -> str:
        if probability >= 0.6:
            return "high"
        if probability >= 0.3:
            return "medium"
        return "low"


def _humanize_feature_name(raw_name: str) -> str:
    """Turn a ColumnTransformer output name like
    'categorical__Contract_Month-to-month' into 'Contract: Month-to-month'."""
    name = raw_name.split("__", 1)[-1]
    if "_" in name and any(name.startswith(f"{col}_") for col in CATEGORICAL_FEATURES):
        col, _, value = name.partition("_")
        return f"{col}: {value}"
    return name
