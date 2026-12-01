import unittest

from app import app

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

    def test_bad_category_rejected(self):
        r = self.c.post("/predict", json=dict(GOOD, Contract="Lifetime"))
        self.assertEqual(r.status_code, 400)

    def test_out_of_range_rejected(self):
        r = self.c.post("/predict", json=dict(GOOD, tenure=-5))
        self.assertEqual(r.status_code, 400)

    def test_no_internet_normalises_addons(self):
        r = self.c.post("/predict", json=dict(GOOD, InternetService="No", OnlineSecurity="Yes"))
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
