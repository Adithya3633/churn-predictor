"""Load and clean the Kaggle Telco Customer Churn CSV."""
import pandas as pd

from .schema import INPUT_COLUMNS, TARGET


def load_dataset(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df = df.dropna(subset=INPUT_COLUMNS + [TARGET]).drop_duplicates()
    y = (df[TARGET] == "Yes").astype(int)
    return df[INPUT_COLUMNS].reset_index(drop=True), y.reset_index(drop=True)
