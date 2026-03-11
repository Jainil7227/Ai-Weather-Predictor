"""
app.py
------
Flask web application that:
  • Serves an interactive energy-forecasting dashboard (GET /)
  • Exposes a REST prediction API (POST /predict)
  • Exposes a 24-hour forecast endpoint (GET /forecast)
  • Exposes a 7-day weekly forecast endpoint (GET /weekly-forecast)

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import logging

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH    = os.path.join("models", "energy_forecast_model.pkl")
SCALER_PATH   = os.path.join("models", "scaler.pkl")
FEATURES_PATH = os.path.join("models", "features.pkl")

# ── Load model artefacts ──────────────────────────────────────────────────────
_model   = None
_scaler  = None
_features = None


def _load_artefacts():
    global _model, _scaler, _features
    if os.path.exists(MODEL_PATH):
        _model    = joblib.load(MODEL_PATH)
        _scaler   = joblib.load(SCALER_PATH)
        _features = joblib.load(FEATURES_PATH)
        logging.info("Model loaded from %s", MODEL_PATH)
    else:
        logging.warning("Model not found at %s – run train_model.py first.", MODEL_PATH)


_load_artefacts()


# ── Helpers ───────────────────────────────────────────────────────────────────
DAYS   = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["", "January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


def _build_features(hour: int, day: int, month: int) -> np.ndarray:
    """Return a (1, n_features) array ready for the scaler."""
    is_weekend = 1 if day >= 5 else 0
    hour_sin   = np.sin(2 * np.pi * hour / 24)
    hour_cos   = np.cos(2 * np.pi * hour / 24)
    return np.array([[hour, day, month, is_weekend, hour_sin, hour_cos]])


def _predict_one(hour: int, day: int, month: int) -> float:
    arr = _build_features(hour, day, month)
    arr_s = _scaler.transform(arr)
    return float(_model.predict(arr_s)[0])


def _model_ready_response():
    return jsonify({"error": "Model not loaded. Please run train_model.py first."}), 503


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


@app.errorhandler(500)
def internal_error(e):
    return jsonify({"error": "Internal server error"}), 500


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the interactive dashboard."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body (JSON): { "hour": 0-23, "day": 0-6, "month": 1-12 }
    Returns:     { "predicted_energy": <kWh float>, "unit": "kWh", "input": {...} }
    """
    if _model is None:
        return _model_ready_response()

    body = request.get_json(silent=True)
    if not body:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    # Validate and parse inputs
    try:
        hour  = int(body["hour"])
        day   = int(body["day"])
        month = int(body.get("month", 6))
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Required fields: hour (int), day (int); optional: month (int)"}), 400

    if not 0 <= hour <= 23:
        return jsonify({"error": "hour must be 0–23"}), 400
    if not 0 <= day <= 6:
        return jsonify({"error": "day must be 0 (Monday) – 6 (Sunday)"}), 400
    if not 1 <= month <= 12:
        return jsonify({"error": "month must be 1–12"}), 400

    value = _predict_one(hour, day, month)

    return jsonify({
        "predicted_energy": round(value, 2),
        "unit": "kWh",
        "input": {
            "hour":  hour,
            "day":   DAYS[day],
            "month": MONTHS[month],
        },
    })


@app.route("/forecast")
def forecast_24h():
    """
    GET /forecast?day=0&month=6
    Returns the 24-hour hourly forecast for the given day-of-week and month.
    """
    if _model is None:
        return _model_ready_response()

    try:
        day   = int(request.args.get("day",   0))
        month = int(request.args.get("month", 6))
    except (ValueError, TypeError):
        return jsonify({"error": "day and month must be integers"}), 400

    if not 0 <= day <= 6:
        return jsonify({"error": "day must be 0–6"}), 400
    if not 1 <= month <= 12:
        return jsonify({"error": "month must be 1–12"}), 400

    hourly = [
        {"hour": h, "label": f"{h:02d}:00", "predicted_energy": round(_predict_one(h, day, month), 2)}
        for h in range(24)
    ]
    values     = [e["predicted_energy"] for e in hourly]
    peak_hour  = int(np.argmax(values))
    offpk_hour = int(np.argmin(values))

    return jsonify({
        "day":         DAYS[day],
        "month":       MONTHS[month],
        "forecast":    hourly,
        "total_daily": round(sum(values), 2),
        "peak_hour":   peak_hour,
        "min_hour":    offpk_hour,
        "peak_value":  values[peak_hour],
        "min_value":   values[offpk_hour],
    })


@app.route("/weekly-forecast")
def weekly_forecast():
    """
    GET /weekly-forecast?month=6
    Returns daily totals and statistics for all 7 days of the given month.
    """
    if _model is None:
        return _model_ready_response()

    try:
        month = int(request.args.get("month", 6))
    except (ValueError, TypeError):
        return jsonify({"error": "month must be an integer 1–12"}), 400

    if not 1 <= month <= 12:
        return jsonify({"error": "month must be 1–12"}), 400

    weekly = []
    for day in range(7):
        values = [_predict_one(h, day, month) for h in range(24)]
        weekly.append({
            "day":         DAYS[day],
            "daily_total": round(sum(values), 2),
            "avg_hourly":  round(float(np.mean(values)), 2),
            "peak":        round(float(max(values)), 2),
            "min":         round(float(min(values)), 2),
            "is_weekend":  day >= 5,
        })

    return jsonify({
        "month":           MONTHS[month],
        "weekly_forecast": weekly,
        "weekly_total":    round(sum(d["daily_total"] for d in weekly), 2),
    })


@app.route("/health")
def health():
    """Health-check endpoint."""
    return jsonify({
        "status":       "ok",
        "model_loaded": _model is not None,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=5000, debug=debug)
