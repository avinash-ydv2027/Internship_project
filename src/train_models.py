"""Training and evaluation script for EndoPredict (Diabetes) and CrediRisk AI (Credit Risk)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"


def _extract_feature_importances(pipeline: Pipeline, top_n: int = 8) -> list[dict]:
    """Return top feature importances from a fitted preprocessing + RF pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    pairs = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    return [
        {"feature": name.split("__", 1)[-1], "importance": round(float(val), 4)}
        for name, val in pairs
    ]


def train_diabetes_model() -> dict:
    """Train and evaluate the EndoPredict diabetes classification pipeline."""
    df = pd.read_csv(DATA_DIR / "diabetes_prediction_dataset.csv")

    numeric_features = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    binary_features = ["hypertension", "heart_disease"]
    categorical_features = ["gender", "smoking_history"]
    feature_cols = numeric_features + binary_features + categorical_features

    X = df[feature_cols]
    y = df["diabetes"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("bin", "passthrough", binary_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pos_recall = recall_score(y_test, y_pred, pos_label=1)
    cm = confusion_matrix(y_test, y_pred).tolist()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "diabetes_pipeline.joblib")

    metrics = {
        "name": "EndoPredict (Diabetes Prediction)",
        "records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "positive_rate": round(float(y.mean()) * 100, 2),
        "n_estimators": 100,
        "max_depth": 12,
        "accuracy": round(float(accuracy) * 100, 2),
        "roc_auc": round(float(roc_auc) * 100, 2),
        "positive_recall": round(float(pos_recall) * 100, 2),
        "confusion_matrix": cm,
        "top_features": _extract_feature_importances(pipeline),
    }
    print("=== EndoPredict (Diabetes) ===")
    print(f"Accuracy: {metrics['accuracy']}% | ROC-AUC: {metrics['roc_auc']}% | Positive Recall: {metrics['positive_recall']}%")
    print(classification_report(y_test, y_pred, target_names=["Non-diabetic", "Diabetic"]))
    return metrics


def train_credit_model() -> dict:
    """Train and evaluate the CrediRisk AI credit risk classification pipeline."""
    df = pd.read_csv(DATA_DIR / "german_credit_data.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    numeric_features = ["Age", "Credit amount", "Duration", "Job"]
    categorical_features = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
    feature_cols = numeric_features + categorical_features

    X = df[feature_cols]
    # 1 = Good credit, 0 = Bad credit (positive class = good credit)
    y = (df["Risk"].str.strip().str.lower() == "good").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    pos_recall = recall_score(y_test, y_pred, pos_label=1)
    cm = confusion_matrix(y_test, y_pred).tolist()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "credit_pipeline.joblib")

    metrics = {
        "name": "CrediRisk AI (Credit Risk Prediction)",
        "records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "good_credit_rate": round(float(y.mean()) * 100, 2),
        "n_estimators": 150,
        "max_depth": 10,
        "accuracy": round(float(accuracy) * 100, 2),
        "roc_auc": round(float(roc_auc) * 100, 2),
        "positive_recall": round(float(pos_recall) * 100, 2),
        "confusion_matrix": cm,
        "top_features": _extract_feature_importances(pipeline),
    }
    print("=== CrediRisk AI (Credit Risk) ===")
    print(f"Accuracy: {metrics['accuracy']}% | ROC-AUC: {metrics['roc_auc']}% | Positive Recall: {metrics['positive_recall']}%")
    print(classification_report(y_test, y_pred, target_names=["Bad credit", "Good credit"]))
    return metrics


def main() -> None:
    """Train both models and persist metrics summary."""
    all_metrics = {
        "diabetes": train_diabetes_model(),
        "credit": train_credit_model(),
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nSaved models and metrics to {MODELS_DIR}")


if __name__ == "__main__":
    main()
