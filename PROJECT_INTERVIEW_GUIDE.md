# ChurnIQ — Project and Interview Guide

## 1. Project in one sentence

ChurnIQ is an end-to-end telecom customer churn decision-support application: it trains a
scikit-learn classification pipeline on historical customer data, serves churn-risk estimates
through a Flask UI and JSON API, and provides batch scoring and assumption-based campaign
impact estimates.

## 2. Problem statement

Telecom providers can lose recurring revenue when customers cancel service. A retention team
may have thousands of customer records but limited time and budget for outreach. Treating every
customer the same is inefficient; waiting until a customer has already left is too late.

The project addresses this by estimating which customers resemble customers who churned in the
training data. The estimate can help a team prioritize review and outreach. It is decision
support, not a guarantee that a particular customer will leave or that a particular offer will
prevent it.

### What it solves

- **Individual assessment:** enter one customer profile and see its estimated churn probability,
  risk category, and the decision threshold.
- **Prioritization at scale:** upload a CSV, score valid rows, rank customers by estimated risk,
  and identify invalid rows that need correction.
- **Model context:** show global feature signals and one-input-at-a-time sensitivity scenarios.
- **Campaign exploration:** vary a threshold and business assumptions to estimate targeting,
  expected saves, revenue preserved, campaign cost, and net impact.
- **Repeatable serving:** load a pre-trained model artifact at application startup instead of
  retraining for every request.

### Intended users

The interface is intended for a retention analyst, customer-success manager, or product/business
stakeholder who wants to inspect customer risk and explore targeting choices. The tool does not
make or execute customer-contact decisions.

## 3. Professional interview introduction

> “I built ChurnIQ, an end-to-end machine-learning application for telecom churn prioritization.
> I used the 7,043-row Telco Customer Churn dataset, created a reproducible scikit-learn
> preprocessing and classification pipeline, compared Logistic Regression, Random Forest, and
> Histogram Gradient Boosting, and selected the model using stratified cross-validation ROC-AUC.
> I chose the operating threshold from out-of-fold training predictions to optimize churn-class
> F1, keeping the held-out test set separate for final evaluation. The selected model achieved
> 0.848 ROC-AUC and 0.727 recall on the 1,409-row test set. I then served the saved pipeline
> with Flask through single-customer and batch workflows, added a transparent assumption-based
> campaign calculator, and packaged the service for Gunicorn, Render, and Docker. I also added
> input validation and unit tests. I present its outputs as prioritization estimates—not
> causal explanations or guaranteed retention outcomes.”

Adjust the wording to match your own contribution and experience.

## 4. Technology stack and why it is used

| Area | Technology | Role in this project |
|---|---|---|
| Language | Python 3.12.3 | Data preparation, model training, inference, API, and tests. The saved model metadata records Python 3.12.3. |
| Data handling | pandas 3.0.6, NumPy 2.5.4 | Read and clean the CSV, construct feature data, and calculate threshold metrics. |
| Machine learning | scikit-learn 1.9.1 | Preprocessing, cross-validation, hyperparameter search, classification, and evaluation. |
| Model persistence | joblib 1.6.0 | Save and load the fitted preprocessing-plus-classification pipeline. |
| Web/API | Flask 3.1.3 | Render the HTML pages and expose prediction, batch, impact, health, and model-info routes. |
| WSGI serving | Gunicorn 22+ | Run the Flask application as a production WSGI service. |
| UI | Jinja templates, HTML, CSS, browser JavaScript | Render the single-score, batch-scoring, and impact-calculator pages; call the JSON endpoints. |
| Charts | Matplotlib | Generate evaluation and model-analysis charts during training. It is in `requirements-train.txt`, not the serving requirements. |
| Tests | Python `unittest` | Exercise API routes, validation, batch handling, and threshold calculations. |
| Deployment | Docker, Render YAML, Procfile | Provide container and platform startup configuration. |

Pinned runtime dependencies are in [`requirements.txt`](requirements.txt). Training/reporting
dependencies are added through [`requirements-train.txt`](requirements-train.txt). Versions
are pinned because serialized scikit-learn models can be sensitive to library and runtime
versions.

## 5. Repository map

```text
app.py                         Flask application, routes, request handling
churn/
  __init__.py                  Marks churn as a Python package
  data.py                      Dataset loading and cleaning
  features.py                  Custom feature transformer
  impact.py                    Threshold curve and campaign estimate calculations
  predict.py                   Model loading, validation, inference, explanations
  schema.py                    Canonical model-input schema
  train.py                     Model selection, evaluation, reports, artifact creation
data/
  telco_churn.csv              Source dataset; needed to retrain, not to serve predictions
model/
  churn_model.joblib           Saved deployable sklearn pipeline
  meta.json                    Model options, threshold, metrics, and impact curve
  metrics.json                 Model-comparison and held-out test metrics
reports/
  confusion_matrix.png         Held-out classification outcomes
  feature_importance.png       Permutation importance chart
  model_comparison.png         Cross-validation model comparison
  roc_curve.png                Held-out ROC curve
templates/
  index.html                   Single-customer score and explanation UI
  batch.html                   CSV upload, ranked results, and download UI
  impact.html                  Campaign assumption and impact UI
static/
  style.css                    Shared UI styles and responsive typography
tests/
  __init__.py                  Marks tests as a Python package
  test_app.py                  Flask endpoint and workflow tests
  test_impact.py               Threshold curve tests
Dockerfile                     Container image definition
Procfile                       Gunicorn startup command for Heroku-style platforms
render.yaml                    Render service configuration
runtime.txt                    Python runtime version
README.md                      Setup, API, deployment, and usage overview
.gitignore                     Excludes virtual environments, caches, and local secrets
.dockerignore                  Excludes data, reports, tests, and Git metadata from image build
```

### How the files fit together

`churn.schema` defines the columns once. The training flow uses `data.py`, `features.py`, and
`train.py` to prepare data, fit and evaluate a pipeline, then write the model and metadata into
`model/`. At runtime, `app.py` creates one `Predictor`; `predict.py` loads the saved pipeline
and metadata and validates incoming data against the schema. The templates call the Flask
routes, while `impact.py` computes the threshold-dependent business estimates. The tests cover
important API and calculation behavior.

## 6. Data and feature design

The source is the Kaggle Telco Customer Churn dataset. The trained artifact reports 7,043
training records and a churn rate of 26.54%. The target is `Churn`, converted to a binary label:
`Yes` becomes 1 and non-churn becomes 0.

The model expects **17 input columns**:

- 15 categorical columns: `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`,
  `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`,
  `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, and
  `PaymentMethod`.
- 2 numeric columns: `tenure` and `MonthlyCharges`.

The `gender` field is deliberately excluded. `TotalCharges` is excluded because it is largely
redundant with `tenure × MonthlyCharges`. Excluding a sensitive field does not, by itself,
establish that a model is fair; fairness still requires explicit measurement and review.

`data.py` strips column and string whitespace, converts `SeniorCitizen` values from 0/1 to
No/Yes, converts numeric fields, removes rows missing required inputs or target and drops
duplicates. The schema is kept in one place so the trainer, inference code, and batch template
can agree on required model inputs:

```python
# churn/schema.py
CATEGORICAL = [...]
NUMERIC_INPUT = ["tenure", "MonthlyCharges"]
ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
INPUT_COLUMNS = CATEGORICAL + NUMERIC_INPUT
NUMERIC_MODEL = NUMERIC_INPUT + ["num_addons"]
TARGET = "Churn"
```

The `AddFeatures` transformer adds `num_addons`, the count of selected optional services. It is
inside the saved pipeline, which ensures the same feature logic runs in training and serving.

## 7. Model training and evaluation

### Training sequence

1. Load and clean the dataset; separate the 17 inputs from the `Churn` target.
2. Make a stratified 80/20 train/test split using random seed 42. The held-out test set contains
   1,409 rows.
3. Build a scikit-learn pipeline:
   - Add the `num_addons` engineered feature.
   - Standardize numeric features.
   - One-hot encode categorical features with `handle_unknown="ignore"`.
   - Fit the classifier.
4. Compare three classifiers using `GridSearchCV`, stratified five-fold CV, and ROC-AUC scoring:
   Logistic Regression, Random Forest, and `HistGradientBoostingClassifier`.
5. Select the model with the highest mean cross-validation ROC-AUC. In the committed artifacts,
   Gradient Boosting won with CV ROC-AUC 0.8492.
6. Generate out-of-fold probabilities on the training partition and select a threshold that
   maximizes F1 for the churn class. This avoids selecting the threshold on the test set.
7. Evaluate the selected model and threshold once on the held-out test set.
8. Refit the selected configuration on all available data for deployment, save it with joblib,
   and write metadata and charts.

Core pipeline and threshold selection from [`churn/train.py`](churn/train.py):

```python
def build_pipeline(clf):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_MODEL),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("features", AddFeatures()), ("prep", prep), ("clf", clf)])

def best_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])
```

### Reported results

| Metric | Held-out result | How to explain it |
|---|---:|---|
| ROC-AUC | 0.8482 | The model ranks a randomly selected churner above a non-churner about 84.8% of the time. This measures ranking discrimination across thresholds. |
| Recall | 0.7273 | At the selected threshold, the model catches about 72.7% of actual churners. |
| Precision | 0.5702 | Of customers flagged at the selected threshold, about 57.0% were churners in the test set. |
| F1 | 0.6392 | Harmonic balance of precision and recall at the selected threshold. |
| Accuracy | 0.7821 | Overall fraction classified correctly at the selected threshold. |
| Majority-class accuracy | 0.7346 | Accuracy from predicting the majority class; included to contextualize accuracy on imbalanced data. |
| PR-AUC | 0.6589 | Precision-recall summary, useful when the positive class is less common. |
| Operating threshold | 0.5873 | Probability cutoff selected using out-of-fold training predictions to maximize churn-class F1. |

The test-set confusion matrix is 830 true negatives, 205 false positives, 102 false negatives,
and 272 true positives. A threshold balances competing costs: lowering it generally catches more
churners but can increase false positives and outreach costs. The selected threshold is a
modeling choice, not a universally optimal business policy.

The training process is implemented in [`churn/train.py`](churn/train.py); data cleanup is in
[`churn/data.py`](churn/data.py); and the feature transformer is in
[`churn/features.py`](churn/features.py).

## 8. Inference and validation

[`churn/predict.py`](churn/predict.py) loads the fitted pipeline and `meta.json` when the Flask
application starts. The serving path does not need to load the original CSV or train a model.

Incoming profiles are checked against category options and numeric ranges. Dependent fields
are normalized so combinations such as “no phone service” with “multiple lines” are not sent
inconsistent form to the model. Batch inference validates each row independently so valid rows
can still be scored when another row is invalid.

```python
# Simplified from churn/predict.py
row = self._clean(payload)
frame = pd.DataFrame([row])[INPUT_COLUMNS]
probability = float(self.pipeline.predict_proba(frame)[0, 1])
return self._format_prediction(probability)
```

The output contains the probability, risk band, threshold, and the boolean decision
`will_churn` (whether probability meets or exceeds the operating threshold). These are
estimates for prioritization, not certain outcomes.

### Model explanation and what-if scenarios

The app exposes model-wide permutation-importance signals and one-input-at-a-time alternatives
for fields such as contract, security/support, and monthly charges. The scenarios show how the
model output changes when an input changes; they do **not** show that changing that input
causes churn to change. The UI and API return that caveat explicitly. Suggested retention ideas
are simple rule-based prompts, not personalized causal recommendations.

## 9. Application workflows and API

The Flask routes are in [`app.py`](app.py); page markup and browser behavior live in
[`templates/`](templates/).

### User workflows

1. **Single score — `/`:** collect a customer profile, POST to `/predict`, show the risk
   probability and threshold, then call `/explain` to show model signals and sensitivity
   scenarios. A scenario’s Compare action calls `/what-if`.
2. **Batch scoring — `/batch`:** download a CSV template or upload a file to
   `/api/batch-score`. Valid rows are ranked by probability; invalid rows receive row-level
   errors. The UI can download results.
3. **Business impact — `/impact`:** change scenario inputs; the page calls
   `/api/impact-estimate` and displays threshold metrics and approximate campaign economics.

### Routes

| Method and route | Purpose |
|---|---|
| `GET /` | Render the single-customer scoring page. |
| `POST /predict` | Score one JSON or form-encoded profile. |
| `POST /explain` | Return global model signals, sensitivity scenarios, and cautious suggestions. |
| `POST /what-if` | Compare a profile against a changed profile and return the probability delta. |
| `GET /batch` | Render batch scoring workflow. |
| `GET /batch/template.csv` | Download a sample CSV with required columns. |
| `POST /api/batch-score` | Parse, validate, score, sort, and return CSV rows. |
| `GET /impact` | Render the business-impact calculator. |
| `POST /api/impact-estimate` | Calculate an estimate from validated user assumptions. |
| `GET /health` | Basic service and model health response. |
| `GET /model-info` | Return model name, threshold, training date, evaluation, and feature importance. |

The single-profile route accepts JSON or form data and returns validation errors as an HTTP 400
response rather than attempting to score incomplete input:

```python
# app.py
@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({
            "error": "Invalid input",
            "details": ["request body must be an object"],
        }), 400
    try:
        return jsonify(predictor.predict(payload))
    except ValidationError as exc:
        return jsonify({"error": "Invalid input", "details": exc.errors}), 400
```

### Batch safety and behavior

The batch endpoint requires the 17 model input columns, rejects duplicate headers, handles a
UTF-8 BOM, accepts the source dataset’s 0/1 `SeniorCitizen` representation, and ignores
additional columns. It caps uploaded CSV content at 5 MB and batches at 10,000 non-empty
customer rows. The upload is read into memory and closed; the app does not save it as a file.
Malformed or invalid rows are reported rather than silently treated as valid predictions.

The demo has no authentication. It is explicitly intended for synthetic or de-identified data;
do not upload personally identifying information.

## 10. Campaign impact calculation

The calculator reuses the held-out test-set threshold curve and churn prevalence stored in
`model/meta.json`. It does not retrain the model when the threshold slider changes.
[`churn/impact.py`](churn/impact.py) validates bounds and calculates:

```text
expected churners    = customers in scope × held-out test churn rate
targeted customers   = customers in scope × predicted-positive rate at threshold
detected churners    = expected churners × recall at threshold
expected saves       = detected churners × assumed offer success rate
revenue preserved    = expected saves × average monthly bill × retained months
campaign cost        = targeted customers × offer cost per customer
net impact           = revenue preserved − campaign cost
```

This is a directional scenario calculation, **not** a financial forecast. It assumes the
held-out churn rate and threshold metrics apply to the population being considered. It also
uses the user’s average bill, retention duration, success-rate, and offer-cost assumptions; it
does not model margin, discount cannibalization, operational overhead, or causal treatment
effects.

## 11. Deployment and runtime

- `runtime.txt` specifies Python 3.12.3.
- `Dockerfile` uses `python:3.12-slim`, installs runtime requirements, copies the app, model,
  templates, and static assets, then starts Gunicorn.
- `.dockerignore` keeps the source dataset, training reports, tests, caches, and Git metadata out
  of the container build context.
- `.gitignore` excludes local Python caches, virtual environments, and `.env` files.
- `Procfile` provides the Gunicorn command for Heroku-style platforms.
- `render.yaml` configures a Render web service and uses `/health` as its health-check path.
- The source CSV and training dependencies are not copied into the Docker image: production
  inference needs the pre-trained `model/churn_model.joblib` and metadata, not the training data.
- Gunicorn is configured with two workers and a 60-second timeout in deployment commands.

Local run (from the repository root, with the project’s supported Python installed):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Run the unit tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Optional retraining, after installing the training requirements:

```powershell
python -m pip install -r requirements-train.txt
python -m churn.train --data data/telco_churn.csv
```

## 12. Testing and quality evidence

Tests in [`tests/test_app.py`](tests/test_app.py) exercise health and page routes, valid and
invalid prediction inputs, dependent-field normalization, batch CSV handling and ranking,
explanation caveats, what-if comparisons, and impact-estimate inputs. Tests in
[`tests/test_impact.py`](tests/test_impact.py) check threshold-curve precision, recall, and
predicted-positive rate against a small deterministic example.

The project test suite was run during preparation of this guide: **19 tests passed** using
`unittest`. This is evidence for the tested backend behaviors, not a claim of exhaustive
coverage. The repository does not include dedicated browser end-to-end or load tests.

## 13. Important design decisions to explain

- **Keep preprocessing in the model pipeline:** training and inference share feature
  transformations, reducing training-serving skew.
- **Use stratification:** preserve approximate churn proportions in the train/test split and
  cross-validation folds.
- **Select a probability threshold separately from the classifier:** ranking quality and the
  business cost of false negatives/positives are different questions.
- **Keep the test set held out:** threshold tuning uses out-of-fold training predictions;
  reported final metrics use the test set.
- **Use one schema:** the same input-column definition drives training, validation, and the CSV
  template.
- **Validate user input before inference:** reject invalid categories, missing values, and
  out-of-range numbers with explicit errors.
- **Separate training and serving requirements:** serving remains smaller and does not include
  the data-analysis/reporting stack.
- **Present explanations cautiously:** scenario comparisons represent model sensitivity, not
  causal evidence.

## 14. Limitations and responsible-use notes

1. **Dataset scope:** the model reflects one historical telecom dataset. It may not generalize
   to a different provider, geography, time period, or customer mix.
2. **Drift:** churn behavior, pricing, and products change; monitor performance and retrain
   against current, representative data before real use.
3. **No causal guarantee:** a high-risk estimate does not mean an offer will prevent churn.
   Evaluate campaigns through controlled tests where appropriate.
4. **False positives and negatives:** the selected threshold makes a particular trade-off. A
   real business should choose it with outreach capacity and error costs in mind.
5. **No explicit fairness evaluation:** gender is excluded, but proxy effects and group
   performance have not thereby been ruled out.
6. **Impact-estimate assumptions:** the calculator uses aggregate test-set rates and user
   assumptions, and omits several real-world financial factors.
7. **Demo security posture:** the app is unauthenticated; it is not appropriate for sensitive
   customer data without production security, privacy, access-control, and retention controls.
8. **Operational scope:** the project provides batch scoring but no database, job queue,
   persistent customer history, monitoring service, or automated campaign execution.

## 15. Interview questions and suggested answers

### Why did you choose ROC-AUC for model selection?

ROC-AUC compares ranking performance across possible thresholds. At model-selection time,
there is not one business threshold that suits every use. I then selected an operating
threshold separately using out-of-fold training predictions and churn-class F1, which balances
precision and recall at that cutoff.

### Why not optimize accuracy?

Churn is the minority class: roughly 26.5% of the data. A model can achieve deceptively high
accuracy by mostly predicting that customers will stay. I report accuracy for context but also
use ROC-AUC, precision, recall, F1, and PR-AUC to describe churn detection.

### How did you avoid using the test set to tune the threshold?

After selecting the model configuration on the training partition, I generated
cross-validated out-of-fold probabilities on that partition and chose the F1-maximizing
threshold there. The 20% holdout was then used for final metrics and the stored threshold
curve.

### Why was Gradient Boosting selected?

It had the strongest five-fold cross-validation ROC-AUC in the recorded comparison: 0.8492,
slightly above Logistic Regression and Random Forest at 0.8451. The selected estimator is
scikit-learn’s `HistGradientBoostingClassifier`.

### What does the threshold mean?

It is a cutoff on the model’s estimated churn probability. At 0.5873, a row is marked
`will_churn` if its predicted probability is at least 0.5873. Lowering the threshold can catch
more churners but also target more customers who will not churn.

### Are the explanation scenarios causal?

No. They change one input at a time and show the model’s response. They are sensitivity
comparisons, not evidence that changing a contract or service will cause a customer to stay.
The app includes this disclaimer in its response and UI.

### How does batch scoring handle errors?

The endpoint validates headers and file limits up front, then validates each row separately.
It returns ranked valid rows and an explicit invalid-row list with row number and error details,
so one invalid record does not prevent other valid records from being scored.

### What would you improve before production use?

I would add authentication and authorization, formal privacy and retention controls, structured
logging and monitoring, model/data drift tracking, explicit subgroup fairness and calibration
analysis, browser end-to-end tests, and a controlled evaluation of retention actions. I would
also validate the campaign assumptions and threshold against the intended business and
population.

## 16. Source files to review before an interview

- [Application routes and orchestration](app.py)
- [Input schema](churn/schema.py)
- [Data cleanup](churn/data.py)
- [Feature engineering](churn/features.py)
- [Training and evaluation](churn/train.py)
- [Inference, validation, and explanations](churn/predict.py)
- [Impact calculations](churn/impact.py)
- [Single-score UI](templates/index.html)
- [Batch-scoring UI](templates/batch.html)
- [Impact UI](templates/impact.html)
- [Runtime dependencies](requirements.txt)
- [Tests](tests/)
- [Existing setup and deployment overview](README.md)
