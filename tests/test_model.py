"""Tests for data cleaning, model predictions, and the API contract.
Uses the actual trained model artifact (committed to the repo) rather
than retraining in every test run - fast, and tests the artifact that
actually gets deployed."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_and_clean
from src.main import app
from src.model import ChurnModel

LOYAL_CUSTOMER = {
    "tenure": 60, "MonthlyCharges": 50.0, "TotalCharges": 3000.0, "SeniorCitizen": 0,
    "gender": "Male", "Partner": "Yes", "Dependents": "Yes", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
    "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
}

AT_RISK_CUSTOMER = {
    "tenure": 1, "MonthlyCharges": 95.0, "TotalCharges": 95.0, "SeniorCitizen": 0,
    "gender": "Female", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}


class TestDataCleaning:
    def test_blank_total_charges_becomes_zero_not_dropped(self):
        df = load_and_clean()
        # the 11 known blank rows are all tenure=0 - confirm none were
        # silently dropped and all have TotalCharges filled to 0.0
        new_customers = df[df["tenure"] == 0]
        assert len(new_customers) > 0
        assert (new_customers["TotalCharges"] == 0.0).all()

    def test_churn_target_is_binary(self):
        df = load_and_clean()
        assert set(df["Churn"].unique()) <= {0, 1}

    def test_no_missing_values_in_feature_columns(self):
        df = load_and_clean()
        for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            assert df[col].isna().sum() == 0, f"{col} has missing values"


class TestChurnModel:
    def test_probability_is_a_valid_probability(self):
        model = ChurnModel()
        result = model.predict(AT_RISK_CUSTOMER)
        assert 0.0 <= result["churn_probability"] <= 1.0

    def test_risk_tier_is_one_of_expected_values(self):
        model = ChurnModel()
        result = model.predict(LOYAL_CUSTOMER)
        assert result["risk_tier"] in ("low", "medium", "high")

    def test_at_risk_profile_scores_higher_than_loyal_profile(self):
        """The actual point of the model: a new, month-to-month, high-bill
        customer should score meaningfully riskier than a long-tenured,
        contracted, lower-bill one."""
        model = ChurnModel()
        at_risk = model.predict(AT_RISK_CUSTOMER)
        loyal = model.predict(LOYAL_CUSTOMER)
        assert at_risk["churn_probability"] > loyal["churn_probability"]

    def test_top_factors_have_expected_shape(self):
        model = ChurnModel()
        result = model.predict(AT_RISK_CUSTOMER)
        assert len(result["top_factors"]) == 4
        for factor in result["top_factors"]:
            assert factor["direction"] in ("increases risk", "decreases risk")
            assert factor["magnitude"] >= 0


class TestAPI:
    @pytest.fixture
    def client(self):
        # TestClient must be entered as a context manager to trigger the
        # app's lifespan startup (which loads the model) - constructing
        # it plain leaves `model` as None and every route 500s.
        with TestClient(app) as c:
            yield c

    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_predict_endpoint(self, client):
        response = client.post("/api/predict", json=AT_RISK_CUSTOMER)
        assert response.status_code == 200
        body = response.json()
        assert "churn_probability" in body
        assert "top_factors" in body

    def test_customers_endpoint_returns_ranked_list(self, client):
        response = client.get("/api/customers?limit=10")
        assert response.status_code == 200
        customers = response.json()
        assert len(customers) == 10
        # ranked highest-risk first
        probs = [c["churn_probability"] for c in customers]
        assert probs == sorted(probs, reverse=True)

    def test_predict_rejects_missing_fields(self, client):
        response = client.post("/api/predict", json={"tenure": 5})
        assert response.status_code == 422
