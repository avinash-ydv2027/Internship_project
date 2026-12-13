"""Flask web application serving EndoPredict (Diabetes) and CrediRisk AI (Credit Risk)."""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

app = Flask(__name__)

diabetes_pipeline = joblib.load(MODELS_DIR / "diabetes_pipeline.joblib")
credit_pipeline = joblib.load(MODELS_DIR / "credit_pipeline.joblib")

with open(MODELS_DIR / "metrics.json", encoding="utf-8") as f:
    model_metrics = json.load(f)


@app.route("/")
def index():
    """Render the unified EndoPredict & CrediRisk AI web interface."""
    return render_template("index.html", metrics=model_metrics)


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "models_loaded": ["diabetes", "credit"]})


@app.route("/api/metrics")
def api_metrics():
    """Return evaluation metrics and top feature importances for both models."""
    return jsonify(model_metrics)


@app.route("/predict/diabetes", methods=["POST"])
def predict_diabetes():
    """Predict diabetes status using the EndoPredict pipeline."""
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        record = pd.DataFrame(
            [
                {
                    "age": float(data["age"]),
                    "bmi": float(data["bmi"]),
                    "HbA1c_level": float(data["HbA1c_level"]),
                    "blood_glucose_level": float(data["blood_glucose_level"]),
                    "hypertension": int(data["hypertension"]),
                    "heart_disease": int(data["heart_disease"]),
                    "gender": str(data["gender"]),
                    "smoking_history": str(data["smoking_history"]),
                }
            ]
        )
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    pred = int(diabetes_pipeline.predict(record)[0])
    prob_positive = float(diabetes_pipeline.predict_proba(record)[0][1])
    confidence = prob_positive if pred == 1 else (1.0 - prob_positive)

    return jsonify(
        {
            "prediction": pred,
            "label": "Diabetic" if pred == 1 else "Non-diabetic",
            "probability_diabetic": round(prob_positive * 100, 2),
            "confidence": round(confidence * 100, 2),
            "risk_level": "High Risk" if pred == 1 else "Low Risk",
        }
    )


@app.route("/predict/credit", methods=["POST"])
def predict_credit():
    """Predict credit risk using the CrediRisk AI pipeline."""
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        record = pd.DataFrame(
            [
                {
                    "Age": int(data["Age"]),
                    "Credit amount": float(data["Credit amount"]),
                    "Duration": int(data["Duration"]),
                    "Job": int(data["Job"]),
                    "Sex": str(data["Sex"]),
                    "Housing": str(data["Housing"]),
                    "Saving accounts": str(data["Saving accounts"]),
                    "Checking account": str(data["Checking account"]),
                    "Purpose": str(data["Purpose"]),
                }
            ]
        )
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": f"Invalid input: {exc}"}), 400

    pred = int(credit_pipeline.predict(record)[0])
    prob_good = float(credit_pipeline.predict_proba(record)[0][1])
    confidence = prob_good if pred == 1 else (1.0 - prob_good)

    return jsonify(
        {
            "prediction": pred,
            "label": "Good Credit" if pred == 1 else "Bad Credit",
            "probability_good": round(prob_good * 100, 2),
            "confidence": round(confidence * 100, 2),
            "risk_level": "Low Risk" if pred == 1 else "High Risk",
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
