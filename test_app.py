"""Automated unit and API integration tests for Password Strength Classifier."""

from __future__ import annotations

import unittest
from app import app, load_model_artifacts
from features import FEATURE_NAMES, extract_features_dict, extract_features_vector


class TestFeatureExtraction(unittest.TestCase):
    def test_feature_count_and_order(self):
        vec = extract_features_vector("P@ssw0rd!2026")
        self.assertEqual(len(vec), len(FEATURE_NAMES))
        self.assertEqual(len(vec), 15)

    def test_character_counts_sum_to_length(self):
        for pw in ["abc", "Pass123!", "A1!éü", "00000000000000"]:
            f = extract_features_dict(pw)
            total = (
                f["lowercase_count"]
                + f["uppercase_count"]
                + f["digit_count"]
                + f["special_count"]
            )
            self.assertEqual(total, f["length"])

    def test_repeat_and_sequential_detection(self):
        f = extract_features_dict("aaa123cba")
        self.assertEqual(f["longest_repeat_run"], 3)
        self.assertGreaterEqual(f["sequential_pattern_count"], 2)


class TestFlaskAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_model_artifacts()
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_homepage_renders(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Password Strength Classifier", resp.data)

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        data = resp.get_json()
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["feature_count"], 15)

    def test_empty_password_rejected(self):
        resp = self.client.post("/predict", json={"password": ""})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("error", resp.get_json())

    def test_invalid_payload_rejected(self):
        resp = self.client.post("/predict", json={"wrong_key": "abc"})
        self.assertEqual(resp.status_code, 400)
        resp2 = self.client.post("/predict", data="not json", content_type="text/plain")
        self.assertEqual(resp2.status_code, 400)

    def test_control_char_rejected(self):
        resp = self.client.post("/predict", json={"password": "abc\x00def"})
        self.assertEqual(resp.status_code, 400)

    def test_predictions_across_strength_classes(self):
        cases = [
            ("abc", "Weak"),
            ("12345", "Weak"),
            ("pass123", "Weak"),
            ("hello1234", "Medium"),
            ("Summer2026", "Medium"),
            ("P@ssw0rd!2026#Sec", "Strong"),
            ("Correct-Horse-Battery-99!", "Strong"),
        ]
        for pw, expected in cases:
            resp = self.client.post("/predict", json={"password": pw})
            self.assertEqual(resp.status_code, 200, msg=f"Failed for length {len(pw)}")
            data = resp.get_json()
            self.assertEqual(data["label"], expected)
            self.assertEqual(data["counts"]["length"], len(pw))
            self.assertIsNotNone(data["confidence"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
