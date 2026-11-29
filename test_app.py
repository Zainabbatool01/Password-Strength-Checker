"""
Phase 8: Pure Python Automated Backend & API Integration Test Suite
Uses Python standard library only (urllib.request + threading) to test all 12
scenarios against the pure-Python http.server backend.
"""

import json
import os
import threading
import urllib.error
import urllib.request

from app import create_server


def request_json(url: str, method: str = "GET", body=None, content_type: str = "application/json"):
    headers = {}
    data = None
    if body is not None:
        if isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = content_type

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read().decode("utf-8")


def run_tests():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    results = []
    try:
        # 1. Health check
        status, _, text = request_json(f"{base_url}/health")
        assert status == 200
        health_data = json.loads(text)
        assert health_data["model_loaded"] is True
        results.append({"test": "GET /health", "status": status, "passed": True})

        # 2. Frontend HTML served at /
        status, _, text = request_json(f"{base_url}/")
        assert status == 200 and "Password Strength Checker" in text
        results.append({"test": "GET / (HTML frontend)", "status": status, "passed": True})

        # 3. Empty password input
        status, _, text = request_json(f"{base_url}/predict", method="POST", body={"password": ""})
        assert status == 400
        results.append({
            "test": "Empty password input",
            "status": status,
            "error": json.loads(text).get("error"),
            "passed": True,
        })

        # 4-6. Invalid API requests
        for label, body, ctype in [
            ("Invalid API: missing password key", {"text": "abc"}, "application/json"),
            ("Invalid API: non-JSON body", "password=abc", "text/plain"),
            ("Invalid API: non-string password", {"password": 12345}, "application/json"),
        ]:
            status, _, text = request_json(f"{base_url}/predict", method="POST", body=body, content_type=ctype)
            assert status == 400, f"{label} expected 400, got {status}"
            results.append({
                "test": label,
                "status": status,
                "error": json.loads(text).get("error"),
                "passed": True,
            })

        # 7-12. Fictional password categories
        test_cases = [
            ("Very short password", "a1b"),
            ("Lowercase letters only", "sunshine"),
            ("Uppercase and lowercase letters", "BlueSkyCloud"),
            ("Password containing numbers", "riverstone42"),
            ("Password containing special characters", "Sky!Blue#9"),
            ("Longer complex password", "K9!mP2$vL8@qR4zT"),
        ]

        for desc, pw in test_cases:
            status, headers, text = request_json(f"{base_url}/predict", method="POST", body={"password": pw})
            assert status == 200, f"{desc} failed with {status}"
            data = json.loads(text)
            assert data["strength"] in {"Weak", "Medium", "Strong"}
            assert data["features"]["length"] == len(pw)
            cc = headers.get("Cache-Control", "")
            assert cc.startswith("no-store")
            results.append({
                "test": desc,
                "status": status,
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

        print(f"ALL {len(results)} PURE-PYTHON API & INTEGRATION TESTS PASSED!")
        print(json.dumps(results, indent=2))
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    run_tests()
