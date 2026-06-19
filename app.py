import os
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

# ── Flask app setup ───────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Paths to saved models ─────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(__file__)
MODEL_PATH       = os.path.join(BASE_DIR, "models", "linear_regression_model.pkl")
SCALER_PATH      = os.path.join(BASE_DIR, "models", "scaler.pkl")
HEDGE_MODEL_PATH = os.path.join(BASE_DIR, "models", "hedge_ratio_model.pkl")

# ── MCX approximate lot sizes (kg) for hedging recommendation ─────────────────
LOT_SIZES = {
    "Groundnut": 10000,
    "Mustard"  : 10000,
    "Soybean"  : 10000,
    "Sunflower": 10000,
}

# ── Load models once at startup (not on every request) ───────────────────────
def load_models():
    """Load all three saved models from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model file not found. Please run  python train_model.py  first."
        )
    model       = joblib.load(MODEL_PATH)
    scaler      = joblib.load(SCALER_PATH)
    hedge_model = joblib.load(HEDGE_MODEL_PATH)
    return model, scaler, hedge_model

try:
    model, scaler, hedge_model = load_models()
    print("[App] [OK] Models loaded successfully.")
except FileNotFoundError as e:
    print(f"[App] [WARN] {e}")
    model = scaler = hedge_model = None


# ════════════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    """Serve the main prediction webpage."""
    return render_template("index.html")

@app.route("/graphs/<path:filename>")
def serve_graphs(filename):
    """Serve the generated performance charts."""
    from flask import send_from_directory
    return send_from_directory(os.path.join(BASE_DIR, "graphs"), filename)

@app.route("/predict", methods=["POST"])
def predict():
    """
    Receive form data (10 features), scale them, predict closing price,
    and return prediction + hedging info as JSON.
    """

    # ── Guard: models must be loaded ─────────────────────────────────────────
    if model is None or scaler is None:
        return jsonify({
            "error": "Models not loaded. Please run python train_model.py first."
        }), 500

    try:
        # ── 1. Read form inputs ───────────────────────────────────────────────
        # These must match the feature order used in preprocessing.py
        open_p        = float(request.form.get("open_price",      0))
        high          = float(request.form.get("high_price",      0))
        low           = float(request.form.get("low_price",       0))
        volume        = float(request.form.get("volume",          0))
        open_interest = float(request.form.get("open_interest",   0))
        seasonal_idx  = float(request.form.get("seasonal_index",  1.0))
        crude_oil     = float(request.form.get("crude_oil",       75.0))
        lag1          = float(request.form.get("lag1_price",      0))
        lag5          = float(request.form.get("lag5_price",      0))
        lag10         = float(request.form.get("lag10_price",     0))
        commodity     = request.form.get("commodity", "Groundnut")
        exposure_kg   = float(request.form.get("exposure_kg",    10000))

        # ── 2. Build feature array in the SAME order as training ──────────────
        #  ["Open","High","Low","Volume","OpenInterest",
        #   "SeasonalIndex","CrudeOil","Close_lag1","Close_lag5","Close_lag10"]
        features = np.array([[open_p, high, low, volume, open_interest,
                               seasonal_idx, crude_oil, lag1, lag5, lag10]])

        # ── 3. Scale features using the saved MinMaxScaler ───────────────────
        features_scaled = scaler.transform(features)

        # ── 4. Predict next-day closing price ─────────────────────────────────
        predicted_price = float(model.predict(features_scaled)[0])

        # ── 5. Compute hedge ratio from the hedge model coefficients ──────────
        hedge_ratio = float(hedge_model.coef_[0][0])

        # ── 6. Recommend futures lots ─────────────────────────────────────────
        lot_size = LOT_SIZES.get(commodity, 10000)
        lots_raw = (hedge_ratio * exposure_kg) / lot_size
        recommended_lots = max(1, round(lots_raw))

        # ── 7. Basic price signal ─────────────────────────────────────────────
        price_change = predicted_price - lag1
        if price_change > 0:
            signal = f"📈 Bullish (+₹{price_change:.1f} vs lag1)"
        elif price_change < 0:
            signal = f"📉 Bearish (−₹{abs(price_change):.1f} vs lag1)"
        else:
            signal = "➡️ Neutral"

        # ── 8. Return JSON response ───────────────────────────────────────────
        return jsonify({
            "predicted_price"  : round(predicted_price, 2),
            "hedge_ratio"      : round(hedge_ratio, 4),
            "recommended_lots" : recommended_lots,
            "signal"           : signal,
            "commodity"        : commodity,
            "lot_size_kg"      : lot_size,
            "exposure_kg"      : exposure_kg,
        })

    except ValueError as e:
        return jsonify({"error": f"Invalid input value: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ── Run the app ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[App] Starting Oilseed Price Prediction Flask Server...")
    print("[App] Visit: http://127.0.0.1:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
