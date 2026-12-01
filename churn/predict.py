"""Inference helper: loads the saved pipeline + metadata. Needs NO dataset."""
import json
from pathlib import Path

import joblib
import pandas as pd

from .schema import ADDONS, CATEGORICAL, INPUT_COLUMNS, NUMERIC_INPUT

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class ValidationError(ValueError):
    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = errors


class Predictor:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.pipeline = joblib.load(model_dir / "churn_model.joblib")
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.threshold = self.meta["threshold"]

    def _clean(self, payload):
        errors, row = [], {}
        for col in CATEGORICAL:
            val = payload.get(col)
            if val in (None, ""):
                errors.append(f"{col} is required")
            elif val not in self.meta["options"][col]:
                errors.append(f"{col} must be one of {self.meta['options'][col]}")
            else:
                row[col] = val
        for col in NUMERIC_INPUT:
            try:
                num = float(payload.get(col))
            except (TypeError, ValueError):
                errors.append(f"{col} must be a number")
                continue
            lo, hi = (0, 120) if col == "tenure" else (0, 500)
            if not lo <= num <= hi:
                errors.append(f"{col} must be between {lo} and {hi}")
            row[col] = num
        if errors:
            raise ValidationError(errors)
        # Keep dependent fields consistent (same rules that hold in the training data).
        if row["PhoneService"] == "No":
            row["MultipleLines"] = "No phone service"
        if row["InternetService"] == "No":
            for col in ADDONS:
                row[col] = "No internet service"
        return row

    def predict(self, payload):
        row = self._clean(payload)
        frame = pd.DataFrame([row])[INPUT_COLUMNS]
        prob = float(self.pipeline.predict_proba(frame)[0, 1])
        thr = self.threshold
        level = "High" if prob >= thr else "Medium" if prob >= 0.6 * thr else "Low"
        return {
            "churn_probability": round(prob, 4),
            "will_churn": prob >= thr,
            "risk_level": level,
            "threshold": thr,
        }
