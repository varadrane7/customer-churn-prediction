"""Shared helpers."""

import json
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).parent.parent / "models"
FIGURES_DIR = Path(__file__).parent.parent / "reports" / "figures"


def load_best_pipeline():
    p = MODELS_DIR / "best_pipeline.joblib"
    if not p.exists():
        raise FileNotFoundError("Run model_training.py first.")
    return joblib.load(p)


def load_pipeline(name: str):
    p = MODELS_DIR / f"{name}_pipeline.joblib"
    if not p.exists():
        raise FileNotFoundError(f"No pipeline for {name}.")
    return joblib.load(p)


def load_experiment_log() -> dict:
    p = MODELS_DIR / "experiment_log.json"
    if not p.exists():
        raise FileNotFoundError("Run model_training.py first.")
    with open(p) as f:
        return json.load(f)


def load_shap_values() -> dict:
    p = MODELS_DIR / "shap_values.pkl"
    if not p.exists():
        raise FileNotFoundError("Run evaluation.py first.")
    return joblib.load(p)


def save_figure(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(FIGURES_DIR / f"{name}.png"))
    fig.write_html(str(FIGURES_DIR / f"{name}.html"))
