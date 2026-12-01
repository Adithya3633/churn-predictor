"""Single source of truth for the model's input columns."""

CATEGORICAL = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
NUMERIC_INPUT = ["tenure", "MonthlyCharges"]
ADDONS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
INPUT_COLUMNS = CATEGORICAL + NUMERIC_INPUT          # what a user must provide
NUMERIC_MODEL = NUMERIC_INPUT + ["num_addons"]       # after feature engineering
TARGET = "Churn"
