# Case Study: Churn Predictor

## Business Problem

**Client scenario:** a subscription business (telecom, SaaS, media)
finds out a customer churned *after* they've already left — retention
efforts are reactive by default. Losing a subscriber costs far more to
replace than to retain, but manually reviewing every account for churn
risk isn't feasible past a certain customer base size. What's needed is
a ranked risk list *before* churn happens, with enough explanation
attached that a retention team knows what to actually offer (a better
contract, a discount, a support call) rather than a black-box score they
have to trust blindly.

**Who has this problem:** any subscription business with a customer base
large enough that manual review isn't feasible, and a retention team
that needs to prioritize outreach.

## Solution

A trained, evaluated, and deployed churn model on the IBM Telco Customer
Churn dataset (7,043 real telecom customers, 26.5% churn rate), serving
a retention-team risk dashboard: the highest-risk real customers, ranked
and explained, plus a form to score a hypothetical customer and see how
a change (e.g. switching contract type) moves their risk.

## Architecture

```
data/raw/telco_churn.csv
        |
        v
Load + clean (TotalCharges blank -> $0, not imputed as missing)
        |
        v
ColumnTransformer (scale numeric, one-hot categorical)
        |
        v
Logistic Regression (deployed) & Histogram Gradient Boosting (comparison)
        |                                          |
        v                                          v
models/churn_model.joblib              models/eval_report.json
        |
        v
FastAPI: /api/predict, /api/customers, risk dashboard
```

## Key Architectural Decisions (ADR Log)

### ADR-001: Logistic Regression deployed over the better-scoring Gradient Boosting model
**Decision:** deploy the model with worse raw accuracy/precision.
**Context — the actual numbers:**

| | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (deployed) | 73.8% | 50.4% | 78.3% | **0.842** |
| Histogram Gradient Boosting | **79.1%** | **62.5%** | 52.9% | 0.833 |

**Why the "worse" model was deployed:**
1. ROC-AUC — the metric that matters most for *ranking* risk, which is
   what a "highest-risk list" needs — is actually slightly better for
   logistic regression, not worse.
2. Recall matters more than precision for this specific use case: a
   missed at-risk customer (false negative) is a lost customer with zero
   chance to intervene; a false positive just costs one unnecessary
   retention email. `class_weight="balanced"` was set specifically to
   push recall up, accepting the precision trade explicitly.
3. The coefficients ARE the per-customer explanation, exactly — not an
   approximation from a bolted-on library. A tree ensemble would need
   SHAP or similar added on top to get a comparable per-customer
   explanation, which is a real dependency and a real approximation the
   linear model doesn't need.
**Trade-off:** genuinely lower accuracy/precision on paper — this ADR is
deliberately structured to be defensible on its own terms (measured
numbers, stated reasoning), not to hide that a "worse" model by the
naive metric was chosen on purpose.

### ADR-002: Fill blank `TotalCharges` with $0, not the column mean
**Decision:** the 11 rows with a blank `TotalCharges` string are all
customers with `tenure=0` — brand new accounts that genuinely haven't
been billed yet. Filled with 0.0, not imputed via mean/median.
**Why:** this isn't missing data to guess around — it's a real, known
value (they haven't been charged anything yet). Imputing the column mean
would fabricate a number for something that has a correct, knowable
answer.

### ADR-003: No SHAP dependency — exact coefficient decomposition instead
**Decision:** per-customer "top factors" are computed as
`coefficient × this customer's scaled feature value`, hand-implemented,
not via an explainability library.
**Why:** because the deployed model is linear (ADR-001), this
computation is the *exact* contribution to the model's log-odds, not an
approximation of one — SHAP exists to approximate this for models where
no exact decomposition is possible (like tree ensembles). Using it here
would add a dependency for a capability the model architecture already
provides for free.
**Trade-off:** ties this explainability approach specifically to linear
models — would need to change (likely to SHAP) if a future version
deployed the gradient boosting model instead.

## AI/ML Engineering Notes

- **Classical ML, not an LLM, and that's the correct choice.** Churn
  prediction from structured tabular data (tenure, charges, contract
  type) is a textbook supervised classification problem — an LLM would
  add cost, latency, and non-determinism with no accuracy benefit over a
  model built for exactly this kind of data.
- **Model comparison as a first-class deliverable**, not an afterthought
  — `models/eval_report.json` records both models' full metrics, so the
  deployment decision has evidence behind it rather than being asserted.
- **Explainability was an architectural driver of the model choice**,
  not a feature bolted on after picking the "best" model by accuracy
  alone.

## Engineering Challenges Solved

- Verified the `pandas 3.0` / current `scikit-learn` API surface used
  here actually works as expected before committing to it (e.g.
  `OneHotEncoder`'s current parameter names) — same "verify the
  installed API, don't assume" discipline as the MCP SDK issue in
  Project 4, applied here to a newer major pandas version.
- Directional sanity-tested the model, not just shape/range-tested it: a
  test explicitly asserts a new/month-to-month/high-bill synthetic
  customer scores riskier than a loyal/contracted/lower-bill one — the
  actual point of the model, not just "does it return a number between 0
  and 1."

## Results

- 11/11 tests passing, including the directional sanity check
- Logistic Regression: 73.8% accuracy, 78.3% recall, 0.842 ROC-AUC on a
  held-out test set
- Live-verified predictions on both a clearly high-risk profile (new,
  month-to-month, high monthly charge → 89% churn probability) and a
  clearly low-risk profile (60-month tenure, two-year contract → 1.6%)

## Known Limitations

- **Coefficient contributions are correlated-feature-sensitive** — when
  two features are correlated (e.g. `MonthlyCharges` and `InternetService:
  Fiber optic`, since fiber costs more), a linear model can attribute an
  effect to either depending on how it happened to fit during training.
  A given customer's top-factor list is this model's honest *local*
  explanation, not a causal claim about what would happen if one factor
  changed in isolation.
- No temporal/cohort validation — the train/test split is random, not
  time-based, so this verifies generalization to held-out customers from
  the same snapshot, not to *future* customer cohorts
- Single point-in-time dataset — no drift monitoring, which a real
  production deployment would need
- Dockerfile is written to standard practice (mirrors the working local
  install command exactly) but **not build-tested** in this development
  environment (no Docker available) — stated explicitly rather than
  claimed as verified

## Future Roadmap (Phase 2)

- Time-based train/test split to validate generalization to future
  cohorts, not just held-out same-snapshot customers
- Feature/prediction drift monitoring for a real production deployment
- A/B test framework to measure whether acting on model-flagged
  customers actually reduces churn (the real business validation this
  project doesn't yet close the loop on)

---

## Interview Readiness

**30-second explanation:** "A trained, evaluated, and deployed churn
model — ranks customers by risk and explains exactly why, using
coefficients from the model itself rather than a bolted-on
explainability library."

**2-minute explanation:** the business problem (reactive vs. proactive
retention), the two-model comparison, and the explainability-driven
model choice as the headline engineering decision.

**5-minute technical explanation:** walk the pipeline (clean → transform
→ two models compared → deploy the linear one → serve via FastAPI
dashboard), and explain the exact-vs-approximate explanation distinction
between linear coefficients and SHAP.

**Deep technical explanation:** defend ADR-001 with the actual metrics
table — this is the one decision in the whole portfolio most likely to
get pushback ("why deploy the worse model?"), and it needs the full
reasoning (ROC-AUC, cost-of-errors, exact explainability) ready, not just
a one-line justification.

**AI explanation:** classical ML was the right tool, explicitly not an
LLM — structured tabular data with a clear label is exactly what
supervised learning is for; reach for an LLM here would be technology
chasing the problem rather than the reverse.

**Engineering trade-offs at 10x scale:** batch scoring would replace
per-request `/api/predict` calls for the full customer base; feature
computation would need a proper feature store rather than reading a flat
CSV; model retraining would need a scheduled pipeline with drift
detection rather than manual `python -m src.train` runs.

**Failure scenario:** the model was trained on one historical snapshot;
if customer behavior patterns shift substantially post-training (e.g. a
new competitor, a pricing change), predictions silently degrade with no
current mechanism to detect it — a real, named gap addressed in the
Phase 2 roadmap (drift monitoring), not hidden.

**Business explanation:** a company would pay for this because the cost
of losing a customer is measurably higher than the cost of one
unnecessary retention outreach — a model that's honestly explainable to
non-technical retention staff (not just accurate) is what actually gets
adopted and acted on in practice, which is why explainability was an
architectural driver, not an afterthought.
