"""
Flask backend for Password Strength Classification.

Loads the actual Google Colab-trained scikit-learn model from:
    model/password_strength_model.joblib
and uses the exact same feature extraction logic from features.py.

Privacy guarantee:
- Entered passwords are never stored in a database or file.
- Entered passwords are never printed or logged to the terminal.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from features import FEATURE_NAMES, LABEL_MAP, extract_features_dict, extract_features_vector

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "password_strength_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
FEATURE_CONFIG_PATH = BASE_DIR / "model" / "feature_config.json"

MAX_PASSWORD_LENGTH = 256

app = Flask(__name__, template_folder="templates", static_folder="static")

# Configure logging without ever logging password payloads
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("password_strength_app")

_model: Any = None
_model_metadata: Dict[str, Any] = {}
_model_load_error: Optional[str] = None


def load_model_artifacts() -> bool:
    """Load the Colab-trained model and verify feature configuration."""
    global _model, _model_metadata, _model_load_error
    _model = None
    _model_metadata = {}
    _model_load_error = None

    if not MODEL_PATH.exists():
        _model_load_error = (
            f"Trained model file not found at {MODEL_PATH.name}. "
            "Please run notebooks/password_strength_colab.ipynb in Google Colab "
            "and place the downloaded model in model/password_strength_model.joblib."
        )
        logger.warning(_model_load_error)
        return False

    try:
        if FEATURE_CONFIG_PATH.exists():
            with open(FEATURE_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            expected_features = cfg.get("feature_names")
            if expected_features and list(expected_features) != list(FEATURE_NAMES):
                raise ValueError(
                    "Feature configuration mismatch between model/feature_config.json and features.py."
                )

        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                _model_metadata = json.load(f)

        _model = joblib.load(MODEL_PATH)
        logger.info(
            "Loaded trained model (%s) from %s",
            _model_metadata.get("model_name", type(_model).__name__),
            MODEL_PATH.name,
        )
        return True
    except Exception as exc:  # pragma: no cover
        _model_load_error = f"Failed to load trained model: {exc}"
        logger.error(_model_load_error)
        return False


def validate_password_input(payload: Any) -> tuple[Optional[str], Optional[str]]:
    """Validate incoming JSON request body and password string."""
    if not isinstance(payload, dict):
        return None, "Request body must be a valid JSON object."

    if "password" not in payload:
        return None, "Missing required field: 'password'."

    password = payload["password"]
    if not isinstance(password, str):
        return None, "Field 'password' must be a string."

    if len(password) == 0:
        return None, "Password cannot be empty."

    if len(password) > MAX_PASSWORD_LENGTH:
        return None, f"Password exceeds maximum allowed length of {MAX_PASSWORD_LENGTH} characters."

    if any(ord(c) < 32 or ord(c) == 127 for c in password):
        return None, "Password contains unsupported non-printable control characters."

    return password, None


@app.route("/", methods=["GET"])
def index():
    """Render the main web application interface."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint verifying backend and trained model status."""
    model_loaded = _model is not None
    status_code = 200 if model_loaded else 503
    return (
        jsonify(
            {
                "status": "ok" if model_loaded else "model_not_loaded",
                "model_loaded": model_loaded,
                "model_name": _model_metadata.get("model_name", type(_model).__name__ if model_loaded else None),
                "trained_in": _model_metadata.get("trained_in"),
                "feature_count": len(FEATURE_NAMES),
                "error": _model_load_error,
            }
        ),
        status_code,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Predict password strength using the Colab-trained ML model."""
    if _model is None:
        return (
            jsonify(
                {
                    "error": _model_load_error or "Model is not loaded.",
                }
            ),
            503,
        )

    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json."}), 400

    payload = request.get_json(silent=True)
    password, validation_error = validate_password_input(payload)
    if validation_error is not None or password is None:
        return jsonify({"error": validation_error}), 400

    # Extract exact 15 features matching Colab training
    feat_dict = extract_features_dict(password)
    feat_vector = np.array([extract_features_vector(password)], dtype=np.float32)

    pred_class = int(_model.predict(feat_vector)[0])
    label = LABEL_MAP.get(pred_class, "Unknown")

    confidence: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    if hasattr(_model, "predict_proba"):
        probs = _model.predict_proba(feat_vector)[0]
        confidence = round(float(probs[pred_class]), 4)
        probabilities = {
            LABEL_MAP.get(i, str(i)): round(float(p), 4)
            for i, p in enumerate(probs)
        }

    # Log only non-sensitive metadata (never the password itself)
    logger.info("Prediction served: length=%d predicted_class=%s", feat_dict["length"], label)

    return (
        jsonify(
            {
                "class_id": pred_class,
                "label": label,
                "confidence": confidence,
                "probabilities": probabilities,
                "counts": {
                    "length": feat_dict["length"],
                    "lowercase": feat_dict["lowercase_count"],
                    "uppercase": feat_dict["uppercase_count"],
                    "numerical": feat_dict["digit_count"],
                    "special": feat_dict["special_count"],
                },
                "features": feat_dict,
                "model_info": {
                    "model_name": _model_metadata.get("model_name", type(_model).__name__),
                    "trained_in": _model_metadata.get("trained_in", "Google Colab"),
                },
            }
        ),
        200,
    )


load_model_artifacts()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
