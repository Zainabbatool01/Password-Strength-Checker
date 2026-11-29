"""
Phase 8: Automated Backend & API Integration Test Suite
Tests all required scenarios against the Flask application using fictional passwords only.
"""

import json
import os
from app import app


def run_tests():
    client = app.test_client()
    results = []

    # 1. Health check
    resp = client.get("/health")
    assert resp.status_code == 200, f"Health check failed: {resp.status_code}"
    health_data = resp.get_json()
    assert health_data["model_loaded"] is True
    results.append({"test": "GET /health", "status": resp.status_code, "passed": True})

    # 2. Frontend HTML served at /
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Password Strength Checker" in resp.data
    results.append({"test": "GET / (HTML frontend)", "status": resp.status_code, "passed": True})

    # 3. Empty password input
    resp = client.post("/predict", json={"password": ""})
    assert resp.status_code == 400
    results.append({
        "test": "Empty password input",
        "status": resp.status_code,
        "error": resp.get_json().get("error"),
        "passed": True,
    })

    # 4. Invalid API requests (missing field, non-JSON, non-string)
    for label, kwargs in [
        ("Invalid API: missing password key", {"json": {"text": "abc"}}),
        ("Invalid API: non-JSON body", {"data": "password=abc", "content_type": "text/plain"}),
        ("Invalid API: non-string password", {"json": {"password": 12345}}),
    ]:
        r = client.post("/predict", **kwargs)
        assert r.status_code == 400, f"{label} expected 400, got {r.status_code}"
        results.append({
            "test": label,
            "status": r.status_code,
            "error": r.get_json().get("error"),
            "passed": True,
        })

    # 5-10. Fictional password categories
    test_cases = [
        ("Very short password", "a1b"),
        ("Lowercase letters only", "sunshine"),
        ("Uppercase and lowercase letters", "BlueSkyCloud"),
        ("Password containing numbers", "riverstone42"),
        ("Password containing special characters", "Sky!Blue#9"),
        ("Longer complex password", "K9!mP2$vL8@qR4zT"),
    ]

    for desc, pw in test_cases:
        r = client.post("/predict", json={"password": pw})
        assert r.status_code == 200, f"{desc} failed with {r.status_code}"
        data = r.get_json()
        assert data["strength"] in {"Weak", "Medium", "Strong"}
        assert "features" in data and data["features"]["length"] == len(pw)
        assert r.headers.get("Cache-Control", "").startswith("no-store")
        results.append({
            "test": desc,
            "status": r.status_code,
            "predicted_strength": data["strength"],
            "confidence": data.get("confidence"),
            "length": data["features"]["length"],
            "has_uppercase": data["features"]["has_uppercase"],
            "has_lowercase": data["features"]["has_lowercase"],
            "has_numbers": data["features"]["has_numbers"],
            "has_special_characters": data["features"]["has_special_characters"],
            "passed": True,
        })

    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "api_test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"ALL {len(results)} API & INTEGRATION TESTS PASSED!")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run_tests()
