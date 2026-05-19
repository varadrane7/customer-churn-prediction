"""Smoke test: build + fit + predict a minimal imblearn pipeline."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression

from src.feature_engineering import build_feature_pipeline


def _make_data(n=200):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "Tenure Months": rng.integers(0, 72, n),
        "Monthly Charges": rng.uniform(20, 120, n),
        "Total Charges": rng.uniform(0, 8000, n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "Payment Method": rng.choice(
            ["Electronic check", "Bank transfer (automatic)"], n),
        "Online Security": rng.choice(["Yes", "No"], n),
        "Tech Support": rng.choice(["Yes", "No"], n),
        "Streaming TV": rng.choice(["Yes", "No"], n),
        "Streaming Movies": rng.choice(["Yes", "No"], n),
        "Online Backup": rng.choice(["Yes", "No"], n),
        "Device Protection": rng.choice(["Yes", "No"], n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "Phone Service": rng.choice(["Yes", "No"], n),
        "Paperless Billing": rng.choice(["Yes", "No"], n),
        "Multiple Lines": rng.choice(["Yes", "No"], n),
        "Internet Service": rng.choice(["DSL", "Fiber optic", "No"], n),
        "City": rng.choice(["Los Angeles", "San Francisco"], n),
        "State": rng.choice(["CA", "TX"], n),
        "Zip Code": rng.choice(["90001", "94102"], n),
        "Senior Citizen": rng.integers(0, 2, n),
    })
    # Imbalanced target: ~20% positive
    y = pd.Series((rng.random(n) < 0.2).astype(int))
    return df, y


def _make_pipe(clf):
    steps = build_feature_pipeline().steps + [
        ("smote", SMOTE(random_state=42)),
        ("clf", clf),
    ]
    return ImbPipeline(steps)


def test_pipeline_fit_predict_shape():
    X, y = _make_data()
    pipe = _make_pipe(LogisticRegression(max_iter=200, random_state=42))
    pipe.fit(X, y)
    probas = pipe.predict_proba(X)
    assert probas.shape == (len(X), 2)
    assert ((probas >= 0) & (probas <= 1)).all()


def test_pipeline_predict_binary():
    X, y = _make_data()
    pipe = _make_pipe(LogisticRegression(max_iter=200, random_state=42))
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert set(preds).issubset({0, 1})


def test_pipeline_unseen_data():
    X_train, y_train = _make_data(200)
    X_test, _ = _make_data(20)
    pipe = _make_pipe(LogisticRegression(max_iter=200, random_state=42))
    pipe.fit(X_train, y_train)
    probas = pipe.predict_proba(X_test)
    assert probas.shape == (20, 2)
