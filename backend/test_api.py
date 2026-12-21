import unittest

from backend.app import app, features


class PredictionApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()
        cls.valid_input = {
            feature["name"]: (feature["min"] + feature["max"]) / 2
            for feature in features
        }

    def test_health_includes_prediction_schema(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ok")
        self.assertEqual(
            [feature["name"] for feature in response.json["features"]],
            list(self.valid_input),
        )

    def test_predict_accepts_valid_inputs(self):
        response = self.client.post("/predict", json=self.valid_input)

        self.assertEqual(response.status_code, 200)
        self.assertIsInstance(response.json["predicted_energy"], float)
        self.assertEqual(response.json["unit"], "Wh per 10-minute interval")

    def test_predict_rejects_missing_fields(self):
        response = self.client.post("/predict", json={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("Missing fields", response.json["error"])

    def test_predict_rejects_out_of_range_values(self):
        invalid_input = self.valid_input.copy()
        invalid_input["hour"] = 24

        response = self.client.post("/predict", json=invalid_input)

        self.assertEqual(response.status_code, 400)
        self.assertIn("Hour of day", response.json["error"])

    def test_predict_rejects_non_numeric_values(self):
        invalid_input = self.valid_input.copy()
        invalid_input["hour"] = "evening"

        response = self.client.post("/predict", json=invalid_input)

        self.assertEqual(response.status_code, 400)
        self.assertIn("must be a number", response.json["error"])


if __name__ == "__main__":
    unittest.main()
