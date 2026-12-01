"""Flask app serving the trained churn model.  Run: gunicorn app:app"""
from flask import Flask, jsonify, render_template, request

from churn.predict import Predictor, ValidationError

app = Flask(__name__)
predictor = Predictor()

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


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict()
    try:
        return jsonify(predictor.predict(payload))
    except ValidationError as exc:
        return jsonify({"error": "Invalid input", "details": exc.errors}), 400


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
