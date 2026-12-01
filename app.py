"""Flask app serving the trained churn model.  Run: gunicorn app:app"""
import csv
import io

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from churn.impact import ImpactInputError, estimate_business_impact
from churn.predict import Predictor, ValidationError
from churn.schema import INPUT_COLUMNS

app = Flask(__name__)
MAX_BATCH_BYTES = 5 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_BATCH_BYTES + 64 * 1024
predictor = Predictor()
MAX_BATCH_ROWS = 10000

LABELS = {
    "SeniorCitizen": "Senior citizen", "Partner": "Has partner", "Dependents": "Has dependents",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}


@app.get("/")
def index():
    m = predictor.meta
    return render_template("index.html", options=m["options"], labels=LABELS,
                           meta=m, metrics=m["test_metrics"],
                           importance=m["feature_importance"][:6])


@app.get("/batch")
def batch_page():
    return render_template("batch.html", meta=predictor.meta, labels=LABELS,
                           input_columns=INPUT_COLUMNS, max_batch_rows=MAX_BATCH_ROWS)


@app.get("/impact")
def impact_page():
    return render_template("impact.html", meta=predictor.meta)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid input", "details": ["request body must be an object"]}), 400
    try:
        return jsonify(predictor.predict(payload))
    except ValidationError as exc:
        return jsonify({"error": "Invalid input", "details": exc.errors}), 400


@app.post("/explain")
def explain():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A customer profile is required"}), 400
    try:
        return jsonify(predictor.explain(payload))
    except ValidationError as exc:
        return jsonify({"error": "Invalid input", "details": exc.errors}), 400


@app.post("/what-if")
def what_if():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON object is required"}), 400
    try:
        return jsonify(predictor.compare(payload.get("profile"), payload.get("changes")))
    except ValidationError as exc:
        return jsonify({"error": "Invalid scenario", "details": exc.errors}), 400


@app.get("/batch/template.csv")
def batch_template():
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["customerID"] + INPUT_COLUMNS)
    example = {
        "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "tenure": 12, "MonthlyCharges": 70,
    }
    writer.writerow(["sample-001"] + [example[column] for column in INPUT_COLUMNS])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=churn-batch-template.csv"},
    )


@app.post("/api/batch-score")
def batch_score():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a CSV file to score"}), 400
    try:
        raw_contents = uploaded.read(MAX_BATCH_BYTES + 1)
    finally:
        uploaded.close()
    if len(raw_contents) > MAX_BATCH_BYTES:
        return jsonify({"error": "CSV files must be 5 MB or smaller"}), 413
    try:
        contents = raw_contents.decode("utf-8-sig")
    except UnicodeDecodeError:
        return jsonify({"error": "The CSV must be encoded as UTF-8"}), 400

    reader = csv.reader(io.StringIO(contents, newline=""))
    try:
        headers = next(reader, None)
        if not headers:
            return jsonify({"error": "The CSV is empty"}), 400
        headers = [header.strip() for header in headers]
        if len(set(headers)) != len(headers):
            return jsonify({"error": "The CSV contains duplicate column names"}), 400
        missing = [column for column in INPUT_COLUMNS if column not in headers]
        if missing:
            return jsonify({
                "error": "The CSV is missing required columns",
                "missing_columns": missing,
            }), 400

        candidates, invalid = [], []
        row_count = 0
        for row_number, values in enumerate(reader, start=2):
            if not values or all(not value.strip() for value in values):
                continue
            row_count += 1
            if row_count > MAX_BATCH_ROWS:
                return jsonify({"error": f"A batch may contain at most {MAX_BATCH_ROWS} customer rows"}), 400
            if len(values) != len(headers):
                invalid.append({
                    "row_number": row_number,
                    "customer_id": f"Row {row_number}",
                    "status": "Invalid",
                    "error": f"Expected {len(headers)} values but found {len(values)}",
                })
                continue
            payload = dict(zip(headers, (value.strip() for value in values)))
            customer_id = payload.get("customerID", "").strip() or f"Row {row_number}"
            if payload.get("SeniorCitizen") == "0":
                payload["SeniorCitizen"] = "No"
            elif payload.get("SeniorCitizen") == "1":
                payload["SeniorCitizen"] = "Yes"
            candidates.append({
                "row_number": row_number,
                "customer_id": customer_id,
                "payload": payload,
            })
    except csv.Error as exc:
        return jsonify({"error": f"Could not parse CSV: {exc}"}), 400

    scored = []
    predictions = predictor.predict_many([row["payload"] for row in candidates])
    for row, result in zip(candidates, predictions):
        if result["errors"]:
            invalid.append({
                "row_number": row["row_number"],
                "customer_id": row["customer_id"],
                "status": "Invalid",
                "error": "; ".join(result["errors"]),
            })
            continue
        prediction = result["prediction"]
        scored.append({
            "row_number": row["row_number"],
            "customer_id": row["customer_id"],
            "churn_probability": prediction["churn_probability"],
            "risk_level": prediction["risk_level"],
            "will_churn": prediction["will_churn"],
            "contract": row["payload"].get("Contract", ""),
            "tenure": row["payload"].get("tenure", ""),
            "monthly_charges": row["payload"].get("MonthlyCharges", ""),
            "status": "Scored",
        })

    scored.sort(key=lambda result: (-result["churn_probability"], result["row_number"]))
    for rank, result in enumerate(scored, start=1):
        result["rank"] = rank
    invalid.sort(key=lambda result: result["row_number"])
    return jsonify({
        "scored_count": len(scored),
        "invalid_count": len(invalid),
        "results": scored + invalid,
    })


@app.post("/api/impact-estimate")
def impact_estimate():
    values = request.get_json(silent=True)
    if not isinstance(values, dict):
        return jsonify({"error": "A JSON object is required"}), 400
    try:
        return jsonify(estimate_business_impact(predictor.meta, values))
    except ImpactInputError as exc:
        return jsonify({"error": str(exc)}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 503


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(exc):
    return jsonify({"error": "CSV files must be 5 MB or smaller", "status": exc.code}), 413


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": predictor.meta["model_name"]})


@app.get("/model-info")
def model_info():
    m = predictor.meta
    return jsonify({k: m[k] for k in ("model_name", "threshold", "trained_at", "training_rows",
                                      "test_metrics", "comparison", "feature_importance")})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
