"""
Data loading and cleaning for the IBM Telco Customer Churn dataset.

WHY THIS DATASET: it's the standard, well-known churn dataset (7,043
telecom customers, 26.5% churned) - a real-world business problem
(subscription churn) with the kind of messy-but-not-too-messy quirks a
production pipeline actually has to handle, not a pre-cleaned toy set.
"""

from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/telco_churn.csv")

# SeniorCitizen is already 0/1 in the source data; tenure and charges are
# the other numeric signals. Everything else is categorical.
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Churn"


def load_and_clean(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV and fix its one real data-quality issue: 11 rows
    have a blank string (not NaN) in TotalCharges - all customers with
    tenure=0, i.e. brand new accounts that haven't been billed yet. That's
    not missing data to impute around, it's a legitimate "$0 billed so
    far" - so it's filled with 0, not the column mean."""
    df = pd.read_csv(path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df[TARGET_COLUMN] = (df[TARGET_COLUMN] == "Yes").astype(int)

    return df


def load_features_and_target(path: Path = RAW_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = load_and_clean(path)
    return df[FEATURE_COLUMNS], df[TARGET_COLUMN]


def categorical_options(path: Path = RAW_PATH) -> dict[str, list[str]]:
    """Real distinct values per categorical column, for building a
    prediction form - pulled from the data itself rather than hardcoded,
    so it can't drift from what the model was actually trained on."""
    df = load_and_clean(path)
    return {col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_FEATURES}
