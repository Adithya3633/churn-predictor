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
        return self._format_prediction(prob)

    def predict_many(self, payloads):
        results = [{"prediction": None, "errors": []} for _ in payloads]
        rows, indexes = [], []
        for index, payload in enumerate(payloads):
            if not isinstance(payload, dict):
                results[index]["errors"] = ["row must be a JSON object"]
                continue
            try:
                row = self._clean(payload)
            except ValidationError as exc:
                results[index]["errors"] = exc.errors
                continue
            rows.append(row)
            indexes.append(index)

        if rows:
            frame = pd.DataFrame(rows, columns=INPUT_COLUMNS)
            probabilities = self.pipeline.predict_proba(frame)[:, 1]
            for index, probability in zip(indexes, probabilities):
                results[index]["prediction"] = self._format_prediction(float(probability))
        return results

    def compare(self, payload, changes):
        if not isinstance(payload, dict):
            raise ValidationError(["profile must be a JSON object"])
        if not isinstance(changes, dict) or not changes:
            raise ValidationError(["changes must be a non-empty JSON object"])
        unknown = sorted(set(changes) - set(INPUT_COLUMNS))
        if unknown:
            raise ValidationError([f"unsupported scenario fields: {', '.join(unknown)}"])

        baseline = self.predict(payload)
        scenario = dict(payload)
        scenario.update(changes)
        outcome = self.predict(scenario)
        return {
            "baseline": baseline,
            "scenario": outcome,
            "changes": changes,
            "probability_delta": round(
                outcome["churn_probability"] - baseline["churn_probability"], 4
            ),
        }

    def explain(self, payload):
        row = self._clean(payload)
        baseline = self._format_prediction(
            float(self.pipeline.predict_proba(pd.DataFrame([row], columns=INPUT_COLUMNS))[0, 1])
        )
        scenario_fields = ("Contract", "OnlineSecurity", "TechSupport", "MonthlyCharges")
        candidates = []
        for field in scenario_fields:
            if field in ADDONS and row["InternetService"] == "No":
                continue
            if field == "MonthlyCharges":
                bounds = self.meta["numeric_ranges"][field]
                values = sorted({
                    round(max(bounds["min"], row[field] - 10), 2),
                    round(min(bounds["max"], row[field] + 10), 2),
                })
            else:
                values = [value for value in self.meta["options"][field] if value != row[field]]
                if field in ADDONS:
                    values = [value for value in values if value != "No internet service"]
            for value in values:
                scenario = dict(row)
                scenario[field] = value
                candidates.append((field, value, scenario))

        scored = self.predict_many([candidate[2] for candidate in candidates])
        best_by_field = {}
        for (field, value, _), result in zip(candidates, scored):
            if result["errors"]:
                continue
            probability = result["prediction"]["churn_probability"]
            current_best = best_by_field.get(field)
            if current_best is None or probability < current_best["probability"]:
                best_by_field[field] = {
                    "feature": field,
                    "current": row[field],
                    "alternative": value,
                    "probability": probability,
                    "probability_delta": round(probability - baseline["churn_probability"], 4),
                }

        scenarios = sorted(
            (item for item in best_by_field.values() if item["probability_delta"] != 0),
            key=lambda item: abs(item["probability_delta"]),
            reverse=True,
        )[:4]

        recommendations = []
        if baseline["risk_level"] == "Low":
            recommendations.append("Continue the usual customer experience; this score is below the model's elevated-risk range.")
        else:
            if row["Contract"] == "Month-to-month":
                recommendations.append("Explore a longer-term plan only if it suits the customer's needs.")
            if row["InternetService"] != "No" and row["TechSupport"] == "No":
                recommendations.append("Consider a service check-in and review available support options.")
            if not recommendations:
                recommendations.append("Review the customer's context before choosing a retention action.")

        return {
            "baseline": baseline,
            "global_drivers": self.meta["feature_importance"][:5],
            "scenarios": scenarios,
            "recommendations": recommendations,
            "explanation_note": "Scenarios change one input at a time. They show model sensitivity, not causal effects or guaranteed outcomes.",
        }

    def _format_prediction(self, probability):
        prob = probability
        thr = self.threshold
        level = "High" if prob >= thr else "Medium" if prob >= 0.6 * thr else "Low"
        return {
            "churn_probability": round(prob, 4),
            "will_churn": prob >= thr,
            "risk_level": level,
            "threshold": thr,
        }
