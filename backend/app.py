import json
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

project_folder = Path(__file__).resolve().parents[1]
model_path = project_folder / "ml" / "models" / "random_forest.pkl"
features_path = project_folder / "ml" / "features.json"

with features_path.open(encoding="utf-8") as features_file:
    features = json.load(features_file)

feature_names = [feature["name"] for feature in features]
model = joblib.load(model_path)

model_features = list(getattr(model, "feature_names_in_", []))
if model_features and model_features != feature_names:
    raise ValueError(
        "The Random Forest model does not match ml/features.json. "
        "Retrain the models with ml/src/train.py."
    )

app = Flask(__name__)
CORS(app)


@app.route("/")
def home():
    return jsonify({
        "status": "ok",
        "model": "Random Forest",
        "features": features,
        "target_unit": "Wh per 10-minute interval",
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a JSON object of prediction inputs."}), 400

    missing = [name for name in feature_names if name not in data]
    unexpected = [name for name in data if name not in feature_names]
    if missing or unexpected:
        details = []
        if missing:
            details.append("Missing fields: " + ", ".join(missing))
        if unexpected:
            details.append("Unexpected fields: " + ", ".join(unexpected))
        return jsonify({"error": "; ".join(details)}), 400

    values = {}
    for feature in features:
        name = feature["name"]
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({"error": f"{feature['label']} must be a number."}), 400
        if not feature["min"] <= value <= feature["max"]:
            return jsonify({
                "error": (
                    f"{feature['label']} must be between "
                    f"{feature['min']} and {feature['max']} {feature['unit']}."
                )
            }), 400
        if not math.isfinite(value):
            return jsonify({"error": f"{feature['label']} must be finite."}), 400
        values[name] = value

    prediction = model.predict(pd.DataFrame([values], columns=feature_names))

    return jsonify({
        "predicted_energy": round(float(prediction[0]), 2),
        "unit": "Wh per 10-minute interval",
    })


if __name__ == "__main__":
    app.run(debug=True)
