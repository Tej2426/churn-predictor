# Churn Predictor

> Which customers are about to churn, and why — a trained, evaluated, and deployed classical ML model that gives a retention team a ranked risk list with the actual factors driving each prediction, not just a score.

## The problem

Losing a subscriber costs far more to replace than to retain, but most
retention efforts are reactive — a team finds out a customer churned
*after* they've already left. What's needed instead is a ranked list of
customers most likely to churn *before* it happens, with enough
explanation attached that a retention team knows what to actually offer
them (a better contract, a discount, a support call) rather than a
black-box score they have to trust blindly.

**Who this is for:** any subscription business (telecom, SaaS, media) with
a customer base large enough that manual review of every account isn't
feasible, and a retention team that needs to prioritize outreach.

## What it does

Trained on the IBM Telco Customer Churn dataset (7,043 real telecom
customers, 26.5% churn rate) — a real subscription business's worth of
signal: tenure, contract type, monthly charges, service add-ons, and
whether the account churned.

- `src/train.py` trains and evaluates two models, and deploys the one
  chosen for a **measured reason**, not a default: see below
- `src/model.py` turns a raw prediction into an actionable explanation —
  the top factors driving *this specific customer's* risk score
- `src/main.py` serves a FastAPI risk dashboard: the highest-risk real
  customers ranked and explained, plus a form to score a hypothetical
  customer and see how a change (e.g. switching contract type) moves
  their risk

## Model choice: Logistic Regression over Gradient Boosting

Two models were trained and compared (`models/eval_report.json`):

| | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** (deployed) | 73.8% | 50.4% | 78.3% | 0.842 |
| Histogram Gradient Boosting | 79.1% | 62.5% | 52.9% | 0.833 |

The gradient boosting model has better raw accuracy and precision. It
was **not** the one deployed:

1. **ROC-AUC — the metric that matters most for ranking risk — is
   actually slightly *better* for logistic regression** (0.842 vs
   0.833), meaning it's at least as good at ordering customers by risk,
   which is what a "highest-risk list" actually needs.
2. **Recall matters more than precision for this use case.** Missing an
   at-risk customer (false negative) means losing them with zero
   chance to intervene. Flagging a customer who was fine (false
   positive) just means one unnecessary retention email. `class_weight
   ="balanced"` was used specifically to push recall up, accepting the
   precision tradeoff — a deliberate choice given what each error type
   actually costs.
3. **The coefficients ARE the explanation**, exactly, not an
   approximation. Every "top factor" shown in the UI is `coefficient ×
   this customer's (scaled) feature value` — the literal contribution to
   the model's log-odds. A tree ensemble would need a separate
   explainability library (e.g. SHAP) bolted on to get a comparable
   per-customer explanation, adding a dependency and a layer of
   approximation for a capability the linear model has for free.

## Architecture

```
data/raw/telco_churn.csv
        |
        v
src/data.py       - load, clean (TotalCharges blank -> 0), feature lists
        |
        v
src/train.py      - ColumnTransformer (scale numeric, one-hot categorical)
        |           + Logistic Regression (deployed) & HistGB (comparison)
        v           -> models/churn_model.joblib, models/eval_report.json
src/model.py      - loads the pipeline, computes per-customer coefficient
        |           contributions for explanation
        v
src/main.py       - FastAPI: /api/predict, /api/customers, dashboard UI
```

## Running it

```bash
pip install -e ".[dev]"

# retrain (optional - a trained model is already committed)
python -m src.train

uvicorn src.main:app --port 8005
# open http://localhost:8005
```

### Docker

```bash
docker build -t churn-predictor .
docker run -p 8005:8005 churn-predictor
```

The Dockerfile mirrors the working local install exactly (`pip install .`
+ `uvicorn`), but hasn't been build-tested in this environment — verify
the build yourself before relying on it in a real deployment.

## Testing

```bash
python -m pytest tests/ -v
```

11 tests: data-cleaning correctness (the blank-`TotalCharges` handling
specifically), prediction shape/range validity, a directional sanity
check (a new month-to-month high-bill customer must score riskier than
a long-tenured contracted one — the actual point of the model), and the
API contract including a validation-error case.

## Known limitations

- **Coefficient contributions are correlated-feature-sensitive.** When
  two features are correlated (e.g. `MonthlyCharges` and `InternetService:
  Fiber optic`, since fiber costs more), a linear model can attribute an
  effect to either one depending on how it happened to fit — a
  individual customer's top-factor list is this model's honest local
  explanation, not a causal claim about what would happen if that one
  factor changed in isolation.
- No temporal/cohort validation — the train/test split is random, not
  time-based, so this doesn't verify the model generalizes to *future*
  customer cohorts, only to held-out customers from the same snapshot.
- Single point-in-time dataset — no monitoring for feature or prediction
  drift over time, which a production deployment would need.

## License

MIT — see [LICENSE](LICENSE).
