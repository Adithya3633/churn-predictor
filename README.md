# ChurnIQ — Telecom Customer Churn Intelligence

**Turn customer data into a clearer retention-prioritization workflow.**

ChurnIQ estimates churn risk from a telecom customer profile, helps teams rank a customer list,
and lets users explore how targeting assumptions affect a campaign estimate. It combines a
trained machine-learning model with a web interface and JSON API.

> **Try the live app:** [Open ChurnIQ](https://churn-predictor-tp2e.onrender.com/)
> **Service health:** [Check `/health`](https://churn-predictor-tp2e.onrender.com/health)
> The live demo is unauthenticated. Use synthetic or de-identified data only.

<p align="center">
  <a href="https://churn-predictor-tp2e.onrender.com/">
    <img src="docs/screenshots/single-score-desktop.png" width="32%" alt="Single-customer churn scoring screen">
  </a>
  <a href="https://churn-predictor-tp2e.onrender.com/batch">
    <img src="docs/screenshots/batch-scoring-desktop.png" width="32%" alt="Batch CSV scoring screen">
  </a>
  <a href="https://churn-predictor-tp2e.onrender.com/impact">
    <img src="docs/screenshots/business-impact-desktop.png" width="32%" alt="Campaign business impact calculator">
  </a>
</p>

## What ChurnIQ does

Telecom teams have finite time and budget for retention outreach. ChurnIQ gives them an
estimate-based way to **prioritize customers for review**, rather than treating every customer
as equally likely to leave. Users can score a single profile, process a CSV, or explore a
threshold and campaign assumptions.

The app is decision support: a high score is not a certainty, a model scenario is not a causal
claim, and an estimated campaign value is not a financial forecast.

### Three workflows

| Workflow | What a user can do |
|---|---|
| **Single customer** | Enter a profile and see its estimated churn probability, risk band, decision threshold, model-wide signals, and one-input-at-a-time sensitivity scenarios. |
| **Batch scoring** | Upload a CSV, rank valid rows by estimated risk, review invalid rows, and download the results. |
| **Business impact** | Adjust the targeting threshold and campaign assumptions to see estimated targets, saves, preserved revenue, campaign costs, and net impact. |

### Model snapshot

| Held-out test metric | Result |
|---|---:|
| ROC-AUC | **0.8482** |
| Recall — churners identified | **0.7273** |
| Precision — flagged customers who churned | **0.5702** |
| F1 score | **0.6392** |
| Accuracy | **0.7821** |
| Majority-class accuracy baseline | 0.7346 |
| Selected operating threshold | **0.5873** |

These are results on a stratified, held-out 20% test split of the Telco Customer Churn dataset
(1,409 test rows). They describe historical test performance, not guaranteed performance on a
future customer population.

## How it works

```text
Telco customer CSV
        │
        ▼
Clean and validate inputs ──► Engineer service-count feature
        │
        ▼
Scale numeric fields + one-hot encode categories
        │
        ▼
Compare classifiers with stratified cross-validation
        │
        ▼
Choose threshold from out-of-fold training predictions
        │
        ▼
Save fitted pipeline + metadata ──► Flask UI and JSON API
                                      ├─ Single-customer score
                                      ├─ Ranked batch results
                                      └─ Threshold-based impact estimate
```

### Training and evaluation

1. Clean the 7,043-row source dataset and separate the `Churn` target from 17 input fields.
2. Make a stratified 80/20 train/test split (random seed 42).
3. Use a scikit-learn pipeline that adds a `num_addons` feature, standardizes numeric fields,
   one-hot encodes categorical fields, and fits a classifier.
4. Compare Logistic Regression, Random Forest, and `HistGradientBoostingClassifier` with
   stratified five-fold grid search using ROC-AUC.
5. Select the classifier with the best cross-validation ROC-AUC. The current saved model is
   **Gradient Boosting** (`HistGradientBoostingClassifier`), with cross-validation ROC-AUC
   **0.8492**.
6. Select the churn decision threshold using out-of-fold predictions on the training partition
   to maximize churn-class F1. The held-out test split is reserved for final evaluation.
7. Refit the selected configuration on all available data for deployment; retain the
   held-out-test metrics as the reported evaluation.

The threshold controls the precision/recall trade-off: lowering it can flag more potential
churners, while also increasing the number of customers who may not churn. The chosen value
should be reviewed against real outreach capacity and business costs.

### Input fields

The model expects **17 fields**: 15 categorical fields (`SeniorCitizen`, `Partner`, `Dependents`,
`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`,
`DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`,
`PaperlessBilling`, `PaymentMethod`) and 2 numeric fields (`tenure`, `MonthlyCharges`).

For batch uploads, `customerID` is optional. Additional columns—including `gender`,
`TotalCharges`, and `Churn`—are ignored. `SeniorCitizen` accepts `No`/`Yes` and the source
dataset's `0`/`1` values.

The feature pipeline is saved with the model so training-time preprocessing and serving-time
preprocessing stay together. The original CSV is required for retraining, but not for normal
inference.

## User workflows in more detail

### 1. Score one customer

Open [Single score](https://churn-predictor-tp2e.onrender.com/), enter account and service
details, and run a prediction. The result includes:

- Estimated churn probability, risk band, and the decision threshold.
- Model-wide feature signals.
- One-field-at-a-time alternatives and a comparison action.
- Cautious follow-up ideas based on simple app rules.

The alternatives describe **model sensitivity**, not what would happen if a business changed a
customer's service or contract.

### 2. Score a customer list

Open [Batch scoring](https://churn-predictor-tp2e.onrender.com/batch), download the sample CSV,
and upload a UTF-8 CSV with the required model inputs. The app checks headers and rows, scores
valid records, sorts them by risk, reports invalid rows, and offers a results download.

- Maximum upload size: **5 MB**.
- Maximum batch size: **10,000 customer rows**.
- Invalid rows include a row number and validation reason.
- Uploaded data is processed for the request and is not saved by the app.

### 3. Explore campaign assumptions

Open [Business impact](https://churn-predictor-tp2e.onrender.com/impact) and adjust the risk
threshold, customer count, average monthly bill, offer cost, success rate, and retention
duration. The calculator uses held-out test-set churn prevalence and threshold metrics to
estimate:

```text
expected saves       = estimated churners × recall × assumed offer success rate
revenue preserved    = expected saves × monthly bill × retained months
campaign cost        = targeted customers × offer cost per customer
estimated net impact = revenue preserved − campaign cost
```

This scenario calculation assumes the test-set rates apply to the population being considered.
It does not include every financial factor or establish that a campaign caused retention.

## Service health

The live health endpoint is [`GET /health`](https://churn-predictor-tp2e.onrender.com/health).
It returns HTTP 200 when the service is responding, with a small JSON body such as:

```json
{
  "status": "ok",
  "model": "Gradient Boosting"
}
```

The Render configuration uses `/health` as its service health-check path. This endpoint confirms
the app is responding; it is not a full model-quality or dependency-monitoring system.

## API reference

| Method and path | Purpose |
|---|---|
| `GET /` | Single-customer scoring page. |
| `POST /predict` | Score one JSON or form-encoded profile. |
| `POST /explain` | Return global model signals and sensitivity scenarios. |
| `POST /what-if` | Compare a baseline profile with changed fields. |
| `GET /batch` | Batch upload and ranked-results page. |
| `GET /batch/template.csv` | Download a sample CSV template. |
| `POST /api/batch-score` | Score and rank a multipart CSV upload. |
| `GET /impact` | Business-impact calculator page. |
| `POST /api/impact-estimate` | Calculate a campaign scenario from JSON assumptions. |
| `GET /health` | Basic app/model health response. |
| `GET /model-info` | Model name, threshold, training date, metrics, and feature importance. |

### Example: score a customer

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "tenure": 2,
    "MonthlyCharges": 85
  }'
```

The response contains `churn_probability`, `risk_level`, `threshold`, and `will_churn`.
Invalid profiles return an HTTP 400 response with details.

Example response for the profile above:

```json
{
  "churn_probability": 0.8613,
  "risk_level": "High",
  "threshold": 0.5873,
  "will_churn": true
}
```

## Technology

| Component | Technology |
|---|---|
| Language | Python 3.12.3 |
| Data handling | pandas 3.0.6, NumPy 2.5.4 |
| Machine learning | scikit-learn 1.9.1 |
| Model artifact | joblib 1.6.0 |
| Web application and API | Flask 3.1.3, Jinja templates, browser JavaScript |
| Styling | CSS |
| Production server | Gunicorn 22+ |
| Reports | Matplotlib |
| Tests | Python `unittest` |
| Deployment | Docker, Render configuration, Procfile |

Runtime package versions are pinned in [`requirements.txt`](requirements.txt) to match the
serialized model environment. Training-only chart dependencies are in
[`requirements-train.txt`](requirements-train.txt).

## Run locally

Use **Python 3.12.3**, matching [`runtime.txt`](runtime.txt) and the model metadata. The
pre-trained model is included, so the source dataset is not needed to run the application.

### Windows PowerShell

```powershell
uv python install 3.12.3
uv venv --python 3.12.3 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [http://localhost:8000](http://localhost:8000).

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Run tests

```bash
python -m unittest discover -s tests -t .
```

### Retrain the model (optional)

Retraining requires the dataset and training dependencies:

```bash
pip install -r requirements-train.txt
python -m churn.train --data data/telco_churn.csv
```

Training writes the fitted model and metadata into `model/`, and evaluation charts into
`reports/`.

## Deployment

The repository includes a Render web-service configuration in [`render.yaml`](render.yaml),
along with a [`Dockerfile`](Dockerfile) and [`Procfile`](Procfile).

- **Render:** create a Web Service from this repository; the included configuration installs
  `requirements.txt`, starts Gunicorn, and checks `/health`.
- **Docker:**

  ```bash
  docker build -t churniq .
  docker run --rm -p 8000:8000 churniq
  ```

- **Other Gunicorn-compatible hosts:** start with
  `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 60`.

The production image includes the application and saved model, not the training CSV or
training reports.

## Project structure

```text
app.py                  Flask pages, API routes, and request handling
churn/
  data.py               Dataset loading and cleanup
  features.py           Custom num_addons transformer
  impact.py             Threshold metrics and campaign estimate calculations
  predict.py            Model loading, validation, inference, and explanations
  schema.py             Canonical model-input schema
  train.py              Model search, evaluation, reports, and saved artifacts
data/
  telco_churn.csv       Source dataset for optional retraining
model/
  churn_model.joblib    Deployable preprocessing + classifier pipeline
  meta.json             Threshold, options, evaluation, and threshold curve
  metrics.json          Model comparison and held-out test metrics
reports/                ROC, confusion matrix, comparison, and importance charts
templates/              Single-score, batch, and impact pages
static/style.css        Shared responsive styles
tests/                  API and threshold-calculation unit tests
docs/screenshots/       README screenshots of the live application
```

## Responsible use and limitations

- **Not a guarantee:** churn probabilities support prioritization; they do not prove an
  individual customer will leave.
- **Not causal:** changing a scenario field only shows how the model responds to that input.
- **Not a financial forecast:** the campaign calculator uses historical test-set rates and user
  assumptions; real outcomes may differ.
- **Historical data:** the model was trained on one telecom dataset and may not generalize to a
  different provider, period, or customer population. Monitor and retrain before real use.
- **Fairness:** `gender` is excluded, but excluding a sensitive attribute does not establish
  fairness or rule out proxy effects.
- **Privacy:** the public demo has no authentication. Do not upload names, contact details,
  account numbers, or other personal information. Use synthetic or de-identified records.

## Further reading

- [Project interview guide](PROJECT_INTERVIEW_GUIDE.md) — architecture, design choices, model
  evaluation, code walkthrough, and interview questions.
