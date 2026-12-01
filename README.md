# ChurnIQ — Customer Churn Predictor

> **Live demo:** [Launch ChurnIQ](https://churn-predictor-tp2e.onrender.com/) ·
> [Health check](https://churn-predictor-tp2e.onrender.com/health)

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

End-to-end machine learning project: predicts whether a telecom customer will cancel their
service. Trained on the Kaggle **Telco Customer Churn** dataset (7,043 customers) and served
through a Flask web app and JSON API.

## Results (held-out 20% test set)

| Metric | Value |
|---|---|
| ROC-AUC | 0.848 |
| Recall (churners caught) | 0.727 |
| Precision | 0.570 |
| F1 | 0.639 |
| Accuracy | 0.782 (majority-class baseline: 0.735) |

Three models were tuned with 5-fold cross-validation (Logistic Regression, Random Forest,
Gradient Boosting). Gradient Boosting won on CV ROC-AUC. The decision threshold was picked on
out-of-fold predictions (not the test set) to maximise F1 for the churn class. Charts are in `reports/`.

## Project structure

```
app.py                Flask app (UI + API)
churn/                schema, cleaning, feature engineering, training, inference
model/                churn_model.joblib + meta.json (the trained, deployable model)
templates/ static/    web UI
tests/                API tests
data/                 Kaggle CSV (only needed for retraining, NOT for deployment)
reports/              ROC curve, confusion matrix, model comparison, feature importance
```

## Run locally

Use Python 3.12 (the saved model was trained with Python 3.12.3; see `runtime.txt`).
Python 3.11 cannot install the pinned NumPy version, and older scikit-learn/NumPy
versions cannot reliably load the saved model.

**Windows PowerShell:**

```powershell
uv python install 3.12.3
uv venv --python 3.12.3 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
python -m unittest discover -s tests -t .
```

## Retrain (optional)

```bash
pip install -r requirements-train.txt
python -m churn.train --data data/telco_churn.csv
```

## Customer workflows

- **Single score:** enter one customer profile to see estimated churn probability, model-wide
  signals, one-input-at-a-time what-if scenarios, and cautious retention ideas. What-if results
  describe model sensitivity, not causal effects.
- **Batch scoring:** upload a UTF-8 CSV with the model's 17 input columns. `customerID` is
  optional; other extra columns (including `gender`, `TotalCharges` and `Churn`) are ignored.
  The original Kaggle `SeniorCitizen` values (`0`/`1`) are accepted as well as `No`/`Yes`.
  The app ranks valid rows, reports invalid rows, and downloads a compact results CSV. Uploads
  are limited to 5 MB and 10,000 rows and are not retained by the app.
- **Business impact:** explore a risk threshold using precision and recall measured on the
  held-out test set. The estimate uses the test-set churn rate and explicitly shows the campaign
  cost and revenue-retention assumptions entered by the user; it is not a financial forecast.

The public demo is unauthenticated. Use synthetic or de-identified data only; do not upload
customer names, contact details, account numbers, or other personal information.

## API

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
 "SeniorCitizen":"No","Partner":"No","Dependents":"No","PhoneService":"Yes",
 "MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No",
 "OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"No",
 "StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
 "PaymentMethod":"Electronic check","tenure":2,"MonthlyCharges":85}'
```

Response: `{"churn_probability":0.8613,"risk_level":"High","threshold":0.5873,"will_churn":true}`
Other routes: `POST /explain`, `POST /what-if`, `POST /api/batch-score` (multipart CSV),
`POST /api/impact-estimate` (JSON), `GET /batch/template.csv`, `GET /health`, and
`GET /model-info`.

## Deploy

**Render (free tier):** push this folder to GitHub, create a *Web Service* from the repo.
`render.yaml` is included, or set Build `pip install -r requirements.txt`,
Start `gunicorn app:app --bind 0.0.0.0:$PORT`.

**Railway / Heroku-style:** the `Procfile` works as is.

**Docker:** `docker build -t churn . && docker run -p 8000:8000 churn`

The dataset is not needed in production. The app loads `model/churn_model.joblib` only.

## Notes and limitations

- `gender` is deliberately excluded from the model, and `TotalCharges` is excluded because it
  is almost entirely `tenure x MonthlyCharges`.
- The dataset is a single telecom snapshot, so the model should be monitored and retrained
  before any real business use.
- `scikit-learn`/`pandas` versions are pinned because a saved model must be loaded with the
  same library version it was trained with.
