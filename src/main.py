"""
Churn Predictor - FastAPI app.

A retention-team-facing risk dashboard: browse customers ranked by churn
probability, see why each one is flagged, and score a hypothetical
customer to see how a change (e.g. switching contract type) would move
their risk.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    categorical_options,
    load_and_clean,
)
from src.model import ChurnModel

templates = Jinja2Templates(directory="ui/templates")

model: ChurnModel | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    model = ChurnModel()
    yield


app = FastAPI(title="Churn Predictor", lifespan=lifespan)


class CustomerInput(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    SeniorCitizen: int
    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def predict(customer: CustomerInput):
    return model.predict(customer.model_dump())


@app.get("/api/customers")
def list_customers(limit: int = 25):
    """Score a sample of real customers from the dataset, ranked highest
    risk first - what a retention team would actually want to triage."""
    df = load_and_clean()
    sample = df.sample(n=min(limit * 4, len(df)), random_state=1)

    scored = []
    for _, row in sample.iterrows():
        customer = row[FEATURE_COLUMNS].to_dict()
        result = model.predict(customer)
        scored.append({
            "customer_id": row["customerID"],
            "tenure": int(row["tenure"]),
            "contract": row["Contract"],
            "monthly_charges": float(row["MonthlyCharges"]),
            "actual_churn": bool(row["Churn"]),
            **result,
        })

    scored.sort(key=lambda c: c["churn_probability"], reverse=True)
    return scored[:limit]


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    report_path = Path("models/eval_report.json")
    eval_report = json.loads(report_path.read_text()) if report_path.exists() else None

    return templates.TemplateResponse(request, "index.html", {
        "eval_report": eval_report,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "category_options": categorical_options(),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8005, reload=True)
