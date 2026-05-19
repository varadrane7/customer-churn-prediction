"""Evaluation: ROC/PR/CM plots, cost analysis, SHAP integration."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import shap
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix,
    roc_auc_score, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

from src.data_loader import get_data
from src.utils import load_pipeline, load_experiment_log, save_figure, MODELS_DIR

FIGURES_DIR = Path(__file__).parent.parent / "reports" / "figures"
RANDOM_STATE = 42


# ── Plots ──────────────────────────────────────────────────────────────────

def plot_roc_curves(pipelines: dict, X_test, y_test) -> go.Figure:
    fig = go.Figure()
    for name, pipe in pipelines.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = auc(fpr, tpr)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={auc_score:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="grey")))
    fig.update_layout(
        title="ROC Curves — All Models",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
    )
    return fig


def plot_pr_curves(pipelines: dict, X_test, y_test) -> go.Figure:
    fig = go.Figure()
    baseline = y_test.mean()
    for name, pipe in pipelines.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=name))
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[baseline, baseline], mode="lines",
                   name=f"No skill ({baseline:.2f})", line=dict(dash="dash", color="grey"))
    )
    fig.update_layout(
        title="Precision-Recall Curves",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template="plotly_white",
    )
    return fig


def plot_confusion_matrix(pipeline, X_test, y_test, threshold: float = 0.5, title: str = "") -> go.Figure:
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig = px.imshow(
        cm,
        text_auto=".2%",
        labels=dict(x="Predicted", y="Actual"),
        x=["Not Churned", "Churned"],
        y=["Not Churned", "Churned"],
        color_continuous_scale="Blues",
        title=title or "Confusion Matrix (Normalized)",
    )
    fig.update_layout(template="plotly_white")
    return fig


def generate_comparison_table(pipelines: dict, X_test, y_test, thresholds: dict | None = None) -> pd.DataFrame:
    rows = []
    for name, pipe in pipelines.items():
        y_proba = pipe.predict_proba(X_test)[:, 1]
        t = (thresholds or {}).get(name, 0.5)
        y_pred = (y_proba >= t).astype(int)
        rows.append({
            "Model": name,
            "ROC-AUC": round(roc_auc_score(y_test, y_proba), 4),
            "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "Threshold": t,
        })
    return pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)


# ── Cost Analysis ────────────────────────────────────────────────────────

def cost_sweep(y_true, y_proba, cost_retention: float = 50, cost_churn: float = 500) -> pd.DataFrame:
    """Sweep thresholds and compute expected total cost per customer."""
    rows = []
    n = len(y_true)
    y_arr = np.array(y_true)
    for t in np.arange(0.0, 1.01, 0.01):
        y_pred = (y_proba >= t).astype(int)
        # TP: correctly flagged churners — we intervene (cost_retention)
        # FP: wrongly flagged — we intervene unnecessarily (cost_retention)
        # FN: missed churners — they churn (cost_churn)
        # TN: correctly not flagged — no cost
        tp = int(((y_pred == 1) & (y_arr == 1)).sum())
        fp = int(((y_pred == 1) & (y_arr == 0)).sum())
        fn = int(((y_pred == 0) & (y_arr == 1)).sum())
        total_cost = (tp + fp) * cost_retention + fn * cost_churn
        rows.append({"threshold": round(t, 2), "total_cost": total_cost,
                     "tp": tp, "fp": fp, "fn": fn})
    return pd.DataFrame(rows)


def plot_cost_analysis(cost_df: pd.DataFrame) -> go.Figure:
    opt_idx = cost_df["total_cost"].idxmin()
    opt = cost_df.loc[opt_idx]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cost_df["threshold"], y=cost_df["total_cost"],
                             mode="lines", name="Expected Cost"))
    fig.add_trace(go.Scatter(x=[opt["threshold"]], y=[opt["total_cost"]],
                             mode="markers", marker=dict(size=12, color="red"),
                             name=f"Optimal (t={opt['threshold']:.2f})"))
    fig.update_layout(
        title="Cost-Sensitive Threshold Analysis",
        xaxis_title="Threshold",
        yaxis_title="Total Expected Cost ($)",
        template="plotly_white",
    )
    return fig


# ── SHAP ─────────────────────────────────────────────────────────────────

def compute_shap_values(pipeline, X_test: pd.DataFrame, model_name: str) -> dict:
    """Compute and cache SHAP values. Returns dict with values + feature names."""
    # Extract the final estimator from imblearn/sklearn pipeline
    clf = pipeline.named_steps["clf"]
    feature_step = pipeline.named_steps["features"]

    # Transform X through feature pipeline (not SMOTE — test data only)
    X_transformed = feature_step.transform(X_test)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    feature_names = (
        list(X_transformed.columns)
        if isinstance(X_transformed, pd.DataFrame)
        else [f"f{i}" for i in range(X_transformed.shape[1])]
    )

    tree_models = ("random_forest", "lightgbm", "xgboost")
    if any(m in model_name.lower() for m in tree_models):
        explainer = shap.TreeExplainer(clf)
    else:
        explainer = shap.LinearExplainer(clf, X_transformed)

    shap_values = explainer.shap_values(X_transformed)
    # For binary classifiers some explainers return list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    result = {
        "shap_values": shap_values,
        "X_transformed": X_transformed if isinstance(X_transformed, np.ndarray) else X_transformed.values,
        "feature_names": feature_names,
        "expected_value": (
            explainer.expected_value[1]
            if isinstance(explainer.expected_value, (list, np.ndarray))
            else explainer.expected_value
        ),
    }

    out = MODELS_DIR / "shap_values.pkl"
    joblib.dump(result, out)
    print(f"SHAP values cached to {out}")
    return result


def plot_shap_bar(shap_data: dict, top_n: int = 15) -> go.Figure:
    vals = np.abs(shap_data["shap_values"]).mean(axis=0)
    names = shap_data["feature_names"]
    idx = np.argsort(vals)[-top_n:]
    fig = go.Figure(go.Bar(x=vals[idx], y=[names[i] for i in idx], orientation="h"))
    fig.update_layout(title=f"Global SHAP Feature Importance (Top {top_n})",
                      xaxis_title="Mean |SHAP|", template="plotly_white")
    return fig


def plot_shap_waterfall(shap_data: dict, sample_idx: int = 0) -> go.Figure:
    sv = shap_data["shap_values"][sample_idx]
    names = shap_data["feature_names"]
    base = float(shap_data["expected_value"])

    order = np.argsort(np.abs(sv))[::-1][:15]
    contributions = [(names[i], float(sv[i])) for i in order]

    labels = [c[0] for c in contributions] + ["Base"]
    values = [c[1] for c in contributions] + [base]
    colors = ["#ef553b" if v > 0 else "#636efa" for v in values]

    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h",
                           marker_color=colors))
    fig.update_layout(title=f"SHAP Waterfall — Customer #{sample_idx}",
                      xaxis_title="SHAP Value", template="plotly_white")
    return fig


# ── Main ─────────────────────────────────────────────────────────────────

def run_evaluation():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X, y = get_data()

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    log = load_experiment_log()
    best_name = log.get("best_model", "xgboost")
    model_names = [k for k in log if k != "best_model"]

    pipelines = {}
    for name in model_names:
        try:
            pipelines[name] = load_pipeline(name)
        except FileNotFoundError:
            print(f"Skipping {name} — pipeline not found")

    if not pipelines:
        raise RuntimeError("No trained pipelines found. Run model_training.py first.")

    thresholds = {name: log[name].get("optimal_threshold", 0.5) for name in model_names if name in log}

    print("Generating evaluation plots...")
    roc_fig = plot_roc_curves(pipelines, X_test, y_test)
    save_figure(roc_fig, "roc_curves")

    pr_fig = plot_pr_curves(pipelines, X_test, y_test)
    save_figure(pr_fig, "pr_curves")

    cm_fig = plot_confusion_matrix(
        pipelines[best_name], X_test, y_test,
        threshold=thresholds.get(best_name, 0.5),
        title=f"Confusion Matrix — {best_name}",
    )
    save_figure(cm_fig, "confusion_matrix")

    comparison = generate_comparison_table(pipelines, X_test, y_test, thresholds)
    print("\nModel Comparison:")
    print(comparison.to_string(index=False))
    comparison.to_csv(FIGURES_DIR / "model_comparison.csv", index=False)

    best_proba = pipelines[best_name].predict_proba(X_test)[:, 1]
    cost_df = cost_sweep(y_test, best_proba)
    cost_fig = plot_cost_analysis(cost_df)
    save_figure(cost_fig, "cost_analysis")
    opt = cost_df.loc[cost_df["total_cost"].idxmin()]
    print(f"\nOptimal threshold: {opt['threshold']:.2f} → total cost: ${opt['total_cost']:,}")

    print("\nComputing SHAP values...")
    shap_data = compute_shap_values(pipelines[best_name], X_test, best_name)
    bar_fig = plot_shap_bar(shap_data)
    save_figure(bar_fig, "shap_importance")
    wf_fig = plot_shap_waterfall(shap_data, sample_idx=0)
    save_figure(wf_fig, "shap_waterfall")

    print("\nEvaluation complete. Figures saved to reports/figures/")


if __name__ == "__main__":
    run_evaluation()
