"""
Phase 6 & Phase 7: Flask Backend API for Password Strength Checker
Loads the trained scikit-learn pipeline and serves the web frontend
along with the POST /predict JSON API endpoint.

Security & Privacy Guarantees:
- User passwords are NEVER logged, printed, stored, or sent externally.
- Responses from /predict set Cache-Control: no-store.
"""

import json
import logging
import os
import joblib
from flask import Flask, jsonify, make_response, render_template, request

from features import extract_single_password_summary

# Reduce Werkzeug request logging noise and ensure no payload data is ever logged
logging.getLogger("werkzeug").setLevel(logging.WARNING)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "password_strength_pipeline.joblib")
EVAL_PATH = os.path.join(BASE_DIR, "results", "evaluation_results.json")

LABEL_MAP = {0: "Weak", 1: "Medium", 2: "Strong"}
MAX_PASSWORD_LENGTH = 256

app = Flask(__name__)

# Load trained ML pipeline once at startup
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at {MODEL_PATH}. Please run 'python train_model.py' first."
    )

model_pipeline = joblib.load(MODEL_PATH)

model_metadata = {"best_model_name": "Trained Classifier"}
if os.path.exists(EVAL_PATH):
    try:
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
            best_name = eval_data.get("best_model_name", "Trained Classifier")
            best_metrics = eval_data.get("models", {}).get(best_name, {})
            model_metadata = {
                "best_model_name": best_name,
                "test_accuracy": best_metrics.get("test_accuracy"),
                "test_f1_macro": best_metrics.get("test_f1_macro"),
                "dataset_total_rows": eval_data.get("dataset_total_rows"),
            }
    except Exception:
        pass


def build_recommendations(features: dict, strength_label: str) -> list[str]:
    """Provide actionable educational tips based on extracted features."""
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


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", model_meta=model_metadata)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model_pipeline is not None,
        "model": model_metadata,
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Invalid request format. Expected application/json."}), 400

    data = request.get_json(silent=True)
    if data is None or "password" not in data:
        return jsonify({"error": "Missing required 'password' field in request body."}), 400

    password = data["password"]
    if not isinstance(password, str):
        return jsonify({"error": "The 'password' field must be a string."}), 400

    if len(password) == 0:
        return jsonify({"error": "Please enter a password to analyze."}), 400

    if len(password) > MAX_PASSWORD_LENGTH:
        return jsonify({
            "error": f"Password is too long (maximum {MAX_PASSWORD_LENGTH} characters allowed)."
        }), 400

    # Perform prediction using the actual trained ML pipeline (never log `password`)
    pred_id = int(model_pipeline.predict([password])[0])
    strength_label = LABEL_MAP.get(pred_id, "Unknown")

    probabilities = None
    confidence = None
    classifier = model_pipeline.named_steps.get("classifier")
    if classifier is not None and hasattr(classifier, "predict_proba"):
        probs = model_pipeline.predict_proba([password])[0]
        probabilities = {LABEL_MAP[i]: round(float(probs[i]), 4) for i in range(len(probs))}
        confidence = round(float(probs[pred_id]), 4)

    features = extract_single_password_summary(password)
    recommendations = build_recommendations(features, strength_label)

    response = make_response(jsonify({
        "strength": strength_label,
        "strength_code": pred_id,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_name": model_metadata.get("best_model_name"),
        "features": features,
        "recommendations": recommendations,
        "disclaimer": (
            "This prediction is a statistical estimate generated by a machine learning model "
            "for educational purposes only and does not guarantee password security."
        ),
    }), 200)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(_error):
    return jsonify({"error": "HTTP method not allowed for this endpoint."}), 405


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
