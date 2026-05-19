"""Train 4 models with SMOTE, stratified CV, RandomizedSearchCV, and threshold tuning."""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_loader import get_data
from src.feature_engineering import build_feature_pipeline

MODELS_DIR = Path(__file__).parent.parent / "models"

warnings.filterwarnings("ignore")

CV_FOLDS = 5
N_ITER = 50
RANDOM_STATE = 42


MODEL_CONFIGS = {
    "logistic_regression": {
        "estimator": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        "param_dist": {
            "clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
            "clf__penalty": ["l2"],
            "clf__solver": ["lbfgs", "saga"],
        },
    },
    "random_forest": {
        "estimator": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "param_dist": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [None, 5, 10, 15, 20],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        },
    },
    "lightgbm": {
        "estimator": LGBMClassifier(
            is_unbalance=True, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
        ),
        "param_dist": {
            "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__n_estimators": [100, 200, 300, 500],
            "clf__max_depth": [-1, 5, 10, 15],
            "clf__num_leaves": [31, 63, 127],
            "clf__subsample": [0.7, 0.8, 1.0],
        },
    },
    "xgboost": {
        "estimator": XGBClassifier(
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "param_dist": {
            "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__n_estimators": [100, 200, 300, 500],
            "clf__max_depth": [3, 5, 7, 10],
            "clf__subsample": [0.7, 0.8, 1.0],
            "clf__colsample_bytree": [0.7, 0.8, 1.0],
            "clf__scale_pos_weight": [1, 2, 3],
        },
    },
}


def _build_imb_pipeline(estimator, feature_pipeline) -> ImbPipeline:
    steps = list(feature_pipeline.steps) + [
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("clf", estimator),
    ]
    return ImbPipeline(steps=steps)


def _tune_threshold(y_true, y_proba) -> float:
    """Find threshold maximizing F1 on validation set."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.01):
        f1 = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return float(best_t)


def train_all(X, y, n_iter: int = N_ITER) -> dict:
    """Train all models, return dict with best model name + artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    experiment_log = {}
    best_name, best_auc, best_pipeline = None, -1.0, None

    for name, config in MODEL_CONFIGS.items():
        print(f"\n--- Training {name} ---")
        feature_pipeline = build_feature_pipeline()
        pipeline = _build_imb_pipeline(config["estimator"], feature_pipeline)

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=config["param_dist"],
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X, y)

        best = search.best_estimator_
        cv_results = cross_validate(
            best, X, y, cv=cv,
            scoring=["roc_auc", "f1", "precision", "recall"],
            return_train_score=False,
        )

        mean_auc = float(np.mean(cv_results["test_roc_auc"]))

        # threshold tuning on full-data proba (approximate; proper val split done at eval time)
        y_proba = search.best_estimator_.predict_proba(X)[:, 1]
        threshold = _tune_threshold(y, y_proba)

        entry = {
            "best_params": search.best_params_,
            "cv_roc_auc_mean": mean_auc,
            "cv_roc_auc_std": float(np.std(cv_results["test_roc_auc"])),
            "cv_f1_mean": float(np.mean(cv_results["test_f1"])),
            "cv_precision_mean": float(np.mean(cv_results["test_precision"])),
            "cv_recall_mean": float(np.mean(cv_results["test_recall"])),
            "optimal_threshold": threshold,
        }
        experiment_log[name] = entry

        model_path = MODELS_DIR / f"{name}_pipeline.joblib"
        joblib.dump(best, model_path)
        print(f"  ROC-AUC: {mean_auc:.4f} | threshold: {threshold:.2f} → saved {model_path.name}")

        if mean_auc > best_auc:
            best_auc, best_name, best_pipeline = mean_auc, name, best

    # Save best model separately for dashboard
    joblib.dump(best_pipeline, MODELS_DIR / "best_pipeline.joblib")
    experiment_log["best_model"] = best_name

    log_path = MODELS_DIR / "experiment_log.json"
    with open(log_path, "w") as f:
        json.dump(experiment_log, f, indent=2)

    print(f"\nBest model: {best_name} (AUC={best_auc:.4f})")
    print(f"Experiment log saved to {log_path}")

    return {"best_model": best_name, "log": experiment_log, "pipeline": best_pipeline}


if __name__ == "__main__":
    print("Loading data...")
    X, y = get_data()
    train_all(X, y)
