"""Training and algorithm selection script for Titanic Survival Prediction.

Compares Logistic Regression, Random Forest, and Gradient Boosting classifiers
on the Titanic dataset, prints evaluation metrics, and persists the winning
scikit-learn Pipeline to ``model.pkl`` alongside ``model_metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "titanic_train.csv"
SUBMISSION_PATH = BASE_DIR / "gender_submission.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

NUMERIC_FEATURES = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "Survived"


def load_training_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load Titanic training features and binary survival target."""
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def get_candidate_models() -> dict[str, Any]:
    """Return candidate classifiers for industry algorithm comparison."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest (Tuned)": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_split=4,
            random_state=42,
        ),
        "Gradient Boosting (Tuned)": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.08,
            random_state=42,
        ),
    }


def build_model_pipeline(classifier: Any) -> Pipeline:
    """Wrap preprocessing and a classifier in a unified scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train candidate models, select the best performer, and save artifacts."""
    X, y = load_training_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, estimator in get_candidate_models().items():
        pipeline = build_model_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        }
        results.append(metrics)
        fitted_pipelines[name] = pipeline

    best_result = max(results, key=lambda r: (r["accuracy"], r["roc_auc"]))
    best_name = best_result["model"]
    best_pipeline = fitted_pipelines[best_name]

    joblib.dump(best_pipeline, model_path)

    submission_rows = (
        int(len(pd.read_csv(SUBMISSION_PATH))) if SUBMISSION_PATH.exists() else 0
    )
    summary = {
        "best_model": best_name,
        "features": FEATURE_COLUMNS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(X)),
        "gender_submission_rows": submission_rows,
        "leaderboard": sorted(
            results, key=lambda r: (r["accuracy"], r["roc_auc"]), reverse=True
        ),
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best_pipeline, summary


def train_fallback_model(data_path: Path = DATA_PATH) -> Pipeline:
    """Train the winning Gradient Boosting pipeline in-memory for Streamlit fallback."""
    X, y = load_training_data(data_path)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_model_pipeline(
        get_candidate_models()["Gradient Boosting (Tuned)"]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


if __name__ == "__main__":
    _, evaluation_summary = train_and_evaluate()
    print("=== Titanic Survival Model Comparison ===")
    for row in evaluation_summary["leaderboard"]:
        print(
            f"{row['model']:28s} | "
            f"Acc: {row['accuracy']:.4f} | "
            f"F1: {row['f1']:.4f} | "
            f"ROC-AUC: {row['roc_auc']:.4f}"
        )
    print(f"\nSaved best model ({evaluation_summary['best_model']}) to {MODEL_PATH.name}")
