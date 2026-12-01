import csv
import io
import unittest

from app import app, predictor
from churn.schema import INPUT_COLUMNS

GOOD = {
    "SeniorCitizen": "No", "Partner": "No", "Dependents": "No", "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
    "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "tenure": 2, "MonthlyCharges": 85.0,
}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.c = app.test_client()

    def test_health(self):
        r = self.c.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["status"], "ok")

    def test_home_page(self):
        self.assertEqual(self.c.get("/").status_code, 200)

    def test_predict_valid(self):
        r = self.c.post("/predict", json=GOOD)
        self.assertEqual(r.status_code, 200)
        out = r.get_json()
        self.assertTrue(0 <= out["churn_probability"] <= 1)
        self.assertIn(out["risk_level"], {"Low", "Medium", "High"})

    def test_risky_customer_scores_higher_than_loyal_customer(self):
        loyal = dict(GOOD, Contract="Two year", tenure=60, MonthlyCharges=40.0,
                     PaymentMethod="Credit card (automatic)", TechSupport="Yes",
                     OnlineSecurity="Yes", Partner="Yes", Dependents="Yes")
        risky = self.c.post("/predict", json=GOOD).get_json()["churn_probability"]
        safe = self.c.post("/predict", json=loyal).get_json()["churn_probability"]
        self.assertGreater(risky, safe)

    def test_form_encoded_input(self):
        r = self.c.post("/predict", data={k: str(v) for k, v in GOOD.items()})
        self.assertEqual(r.status_code, 200)

    def test_missing_field_rejected(self):
        bad = dict(GOOD); bad.pop("Contract")
        r = self.c.post("/predict", json=bad)
        self.assertEqual(r.status_code, 400)

    def test_non_object_prediction_payload_rejected(self):
        response = self.c.post("/predict", json=["not", "a", "profile"])
        self.assertEqual(response.status_code, 400)

    def test_bad_category_rejected(self):
        r = self.c.post("/predict", json=dict(GOOD, Contract="Lifetime"))
        self.assertEqual(r.status_code, 400)

    def test_out_of_range_rejected(self):
        r = self.c.post("/predict", json=dict(GOOD, tenure=-5))
        self.assertEqual(r.status_code, 400)

    def test_no_internet_normalises_addons(self):
        r = self.c.post("/predict", json=dict(GOOD, InternetService="No", OnlineSecurity="Yes"))
        self.assertEqual(r.status_code, 200)

    def test_batch_scores_valid_rows_and_reports_invalid_rows(self):
        loyal = dict(GOOD, Contract="Two year", tenure=60, MonthlyCharges=40.0,
                     PaymentMethod="Credit card (automatic)", TechSupport="Yes",
                     OnlineSecurity="Yes", Partner="Yes", Dependents="Yes")
        rows = [dict(GOOD, customerID="at-risk"), dict(loyal, customerID="loyal"),
                dict(GOOD, customerID="bad", Contract="Lifetime")]
        content = io.StringIO(newline="")
        writer = csv.writer(content)
        writer.writerow(["customerID"] + INPUT_COLUMNS + ["gender", "TotalCharges", "Churn"])
        for row in rows:
            writer.writerow(
                [row.get("customerID", "")] +
                [("0" if row[column] == "No" else "1") if column == "SeniorCitizen" else row[column]
                 for column in INPUT_COLUMNS] +
                ["Not used", "100", "Not used"]
            )

        response = self.c.post(
            "/api/batch-score",
            data={"file": (io.BytesIO(content.getvalue().encode("utf-8")), "customers.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        output = response.get_json()
        self.assertEqual(output["scored_count"], 2)
        self.assertEqual(output["invalid_count"], 1)
        scored = output["results"][:2]
        self.assertGreaterEqual(scored[0]["churn_probability"], scored[1]["churn_probability"])
        self.assertEqual([row["rank"] for row in scored], [1, 2])
        self.assertEqual(output["results"][2]["status"], "Invalid")
        self.assertIn("Contract", output["results"][2]["error"])

    def test_batch_template_contains_required_columns(self):
        response = self.c.get("/batch/template.csv")
        self.assertEqual(response.status_code, 200)
        header = next(csv.reader(io.StringIO(response.get_data(as_text=True))))
        self.assertEqual(header, ["customerID"] + INPUT_COLUMNS)

    def test_batch_page_loads(self):
        response = self.c.get("/batch")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Bring your customer list", response.data)

    def test_explanation_returns_model_sensitivity_and_disclaimer(self):
        response = self.c.post("/explain", json=GOOD)
        self.assertEqual(response.status_code, 200)
        output = response.get_json()
        self.assertTrue(output["global_drivers"])
        self.assertIn("not causal", output["explanation_note"])
        self.assertTrue(output["scenarios"])

    def test_explanation_scenarios_respect_internet_service_dependencies(self):
        connected = self.c.post("/explain", json=GOOD).get_json()
        connected_addons = [
            item for item in connected["scenarios"]
            if item["feature"] in {"OnlineSecurity", "TechSupport"}
        ]
        self.assertTrue(connected_addons)
        self.assertTrue(all(item["alternative"] != "No internet service" for item in connected_addons))

        disconnected_profile = dict(GOOD, InternetService="No")
        disconnected = self.c.post("/explain", json=disconnected_profile).get_json()
        self.assertFalse(any(
            item["feature"] in {"OnlineSecurity", "TechSupport"}
            for item in disconnected["scenarios"]
        ))

    def test_what_if_compares_baseline_and_changed_profile(self):
        changes = {
            "Contract": "Two year", "tenure": 60, "MonthlyCharges": 40.0,
            "PaymentMethod": "Credit card (automatic)", "TechSupport": "Yes",
            "OnlineSecurity": "Yes",
        }
        response = self.c.post("/what-if", json={"profile": GOOD, "changes": changes})
        self.assertEqual(response.status_code, 200)
        output = response.get_json()
        self.assertEqual(output["changes"], changes)
        self.assertLess(output["probability_delta"], 0)

    def test_impact_page_and_estimate(self):
        page = self.c.get("/impact")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Churn-risk threshold", page.data)
        response = self.c.post("/api/impact-estimate", json={
            "threshold": predictor.threshold,
            "customer_count": 1000,
            "monthly_bill": 75,
            "offer_cost": 25,
            "success_rate": 35,
            "months_retained": 12,
        })
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertAlmostEqual(result["precision"], 272 / 477, places=4)
        self.assertAlmostEqual(result["recall"], 272 / 374, places=4)
        self.assertGreater(result["targeted_customers"], 0)

    def test_impact_estimate_rejects_invalid_values(self):
        response = self.c.post("/api/impact-estimate", json={
            "threshold": 1.5, "customer_count": 1000, "monthly_bill": 75,
            "offer_cost": 25, "success_rate": 35, "months_retained": 12,
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("threshold", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
