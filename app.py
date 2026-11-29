"""
Phase 6 & Phase 7: Pure Python Backend Server (Standard Library Only)
Uses Python's built-in http.server (NO Flask, NO Scikit-Learn, NO Joblib).
Serves the plain HTML/CSS/JavaScript frontend from frontend/ and exposes:
  - GET  /           -> frontend/index.html
  - GET  /style.css  -> frontend/style.css
  - GET  /app.js     -> frontend/app.js
  - GET  /health     -> JSON health & model metadata
  - POST /predict    -> JSON password strength prediction from trained ML model

Security & Privacy Guarantees:
- User passwords are NEVER logged, printed, stored, or sent externally.
- /predict responses set Cache-Control: no-store.
"""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from features import extract_lexical_vector, extract_single_password_summary
from ml_models import load_model_json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MODEL_PATH = os.path.join(BASE_DIR, "models", "password_strength_model.json")
EVAL_PATH = os.path.join(BASE_DIR, "results", "evaluation_results.json")

LABEL_MAP = {0: "Weak", 1: "Medium", 2: "Strong"}
MAX_PASSWORD_LENGTH = 256
MAX_BODY_BYTES = 16384

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Please run 'python train_model.py' first."
    )

loaded_bundle = load_model_json(MODEL_PATH)
trained_model = loaded_bundle["model"]
trained_scaler = loaded_bundle["scaler"]
model_uses_scaler = loaded_bundle["uses_scaler"]
model_name = loaded_bundle["model_name"]

model_metadata = {
    "best_model_name": model_name,
    "engine": "Pure Python Standard Library",
}
if os.path.exists(EVAL_PATH):
    try:
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            best_metrics = eval_data.get("models", {}).get(model_name, {})
            model_metadata.update({
                "test_accuracy": best_metrics.get("test_accuracy"),
                "test_f1_macro": best_metrics.get("test_f1_macro"),
                "dataset_total_rows": eval_data.get("dataset_total_rows"),
            })
    except Exception:
        pass


def build_recommendations(features: dict, strength_label: str) -> list[str]:
    tips = []
    if features["length"] < 12:
        tips.append("Increase password length to at least 12 characters.")
    if not features["has_uppercase"]:
        tips.append("Include uppercase letters (A-Z).")
    if not features["has_lowercase"]:
        tips.append("Include lowercase letters (a-z).")
    if not features["has_numbers"]:
        tips.append("Add numeric digits (0-9).")
    if not features["has_special_characters"]:
        tips.append("Add special symbols (e.g., !, @, #, $, %).")
    if features["max_consecutive_repeats"] >= 3:
        tips.append("Avoid repeating the same character 3 or more times in a row.")
    if features["has_common_pattern"]:
        tips.append("Avoid predictable sequences (like '123', 'abc', or 'qwerty').")
    if not tips and strength_label == "Strong":
        tips.append("Great structure! Remember to use a unique password for every account.")
    return tips


class PasswordStrengthHandler(BaseHTTPRequestHandler):
    """Pure Python HTTP request handler serving frontend assets and ML API."""

    def log_message(self, format, *args):
        # Suppress default HTTP access logging so no sensitive request metadata is printed
        return

    def _send_json(self, status_code: int, payload: dict, no_store: bool = False) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, filename: str, content_type: str) -> None:
        filepath = os.path.join(FRONTEND_DIR, filename)
        if not os.path.isfile(filepath):
            self._send_json(404, {"error": "File not found."})
            return
        with open(filepath, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            self._send_static(filename, content_type)
            return

        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "model_loaded": trained_model is not None,
                "model": model_metadata,
            })
            return

        self._send_json(404, {"error": "Endpoint not found."})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/predict":
            self._send_json(404, {"error": "Endpoint not found."})
            return

        content_type = self.headers.get("Content-Type", "")
        if "application/json" not in content_type.lower():
            self._send_json(400, {"error": "Invalid request format. Expected application/json."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        if content_length <= 0 or content_length > MAX_BODY_BYTES:
            self._send_json(400, {"error": "Request body is empty or too large."})
            return

        raw_body = self.rfile.read(content_length)
        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "Malformed JSON payload."})
            return

        if not isinstance(data, dict) or "password" not in data:
            self._send_json(400, {"error": "Missing required 'password' field in request body."})
            return

        password = data["password"]
        if not isinstance(password, str):
            self._send_json(400, {"error": "The 'password' field must be a string."})
            return

        if len(password) == 0:
            self._send_json(400, {"error": "Please enter a password to analyze."})
            return

        if len(password) > MAX_PASSWORD_LENGTH:
            self._send_json(400, {
                "error": f"Password is too long (maximum {MAX_PASSWORD_LENGTH} characters allowed)."
            })
            return

        # Extract features and run prediction using our trained pure-Python ML model
        vec = extract_lexical_vector(password)
        inp = trained_scaler.transform_one(vec) if model_uses_scaler else vec
        pred_id = trained_model.predict_one(inp)
        probs = trained_model.predict_proba_one(inp)

        strength_label = LABEL_MAP.get(pred_id, "Unknown")
        probabilities = {LABEL_MAP[i]: round(float(probs[i]), 4) for i in range(len(probs))}
        confidence = round(float(probs[pred_id]), 4)
        features = extract_single_password_summary(password)
        recommendations = build_recommendations(features, strength_label)

        self._send_json(200, {
            "strength": strength_label,
            "strength_code": pred_id,
            "confidence": confidence,
            "probabilities": probabilities,
            "model_name": model_name,
            "features": features,
            "recommendations": recommendations,
            "disclaimer": (
                "This prediction is a statistical estimate generated by a pure-Python machine learning "
                "model for educational purposes only and does not guarantee password security."
            ),
        }, no_store=True)


def create_server(host: str = "127.0.0.1", port: int = 5000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), PasswordStrengthHandler)


if __name__ == "__main__":
    server = create_server("127.0.0.1", 5000)
    print(f"Password Strength Checker (Pure Python Backend) running at http://127.0.0.1:5000/")
    print(f"Loaded ML Model: {model_name} (from {MODEL_PATH})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()
