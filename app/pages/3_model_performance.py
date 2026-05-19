"""Page 3 — Model Performance: ROC/PR, confusion matrix, cost slider."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split

from src.data_loader import get_data
from src.utils import load_pipeline, load_experiment_log
from src.evaluation import (
    plot_roc_curves, plot_pr_curves, plot_confusion_matrix,
    generate_comparison_table, cost_sweep, plot_cost_analysis,
)

st.title("🤖 Model Performance")

RANDOM_STATE = 42


@st.cache_resource
def load_artifacts():
    log = load_experiment_log()
    model_names = [k for k in log if k != "best_model"]
    pipelines = {}
    for name in model_names:
        try:
            pipelines[name] = load_pipeline(name)
        except FileNotFoundError:
            pass
    return pipelines, log


@st.cache_data
def load_split():
    X, y = get_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return X_test, y_test


try:
    pipelines, log = load_artifacts()
    X_test, y_test = load_split()
except FileNotFoundError as e:
    st.error(f"Artifacts not found: {e}. Run `make train` first.")
    st.stop()

if not pipelines:
    st.warning("No trained models found. Run the training pipeline.")
    st.stop()

best_name = log.get("best_model", list(pipelines.keys())[0])
thresholds = {k: log[k].get("optimal_threshold", 0.5) for k in log if k != "best_model" and k in log}

# ── Model Comparison Table ────────────────────────────────────────────────
st.subheader("Model Comparison")
comparison = generate_comparison_table(pipelines, X_test, y_test, thresholds)
st.dataframe(comparison, use_container_width=True)

st.divider()

# ── ROC / PR Curves ───────────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    fig_roc = plot_roc_curves(pipelines, X_test, y_test)
    st.plotly_chart(fig_roc, use_container_width=True)
with col2:
    fig_pr = plot_pr_curves(pipelines, X_test, y_test)
    st.plotly_chart(fig_pr, use_container_width=True)

st.divider()

# ── Confusion Matrix ──────────────────────────────────────────────────────
st.subheader("Confusion Matrix")
sel_model = st.selectbox("Select model", list(pipelines.keys()),
                         index=list(pipelines.keys()).index(best_name) if best_name in pipelines else 0)
t = thresholds.get(sel_model, 0.5)
fig_cm = plot_confusion_matrix(pipelines[sel_model], X_test, y_test, threshold=t,
                                title=f"Confusion Matrix — {sel_model} (t={t:.2f})")
st.plotly_chart(fig_cm, use_container_width=True)

st.divider()

# ── Cost Analysis Slider ──────────────────────────────────────────────────
st.subheader("Cost-Sensitive Threshold Analysis")
col_a, col_b = st.columns(2)
cost_retention = col_a.number_input("Retention intervention cost ($)", value=50, min_value=1)
cost_churn = col_b.number_input("Revenue lost per churned customer ($)", value=500, min_value=1)

y_proba = pipelines[sel_model].predict_proba(X_test)[:, 1]
cost_df = cost_sweep(y_test, y_proba, cost_retention=cost_retention, cost_churn=cost_churn)
fig_cost = plot_cost_analysis(cost_df)
st.plotly_chart(fig_cost, use_container_width=True)

opt = cost_df.loc[cost_df["total_cost"].idxmin()]
baseline_cost = int(y_test.sum() * cost_churn)
savings = baseline_cost - int(opt["total_cost"])
st.info(
    f"Optimal threshold: **{opt['threshold']:.2f}** → "
    f"Total cost: **${opt['total_cost']:,.0f}** | "
    f"Savings vs. no intervention: **${savings:,.0f}**"
)

# Interactive threshold slider
st.subheader("Threshold Explorer")
t_slider = st.slider("Threshold", 0.0, 1.0, float(opt["threshold"]), 0.01)
row = cost_df[cost_df["threshold"] == round(t_slider, 2)]
if not row.empty:
    r = row.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Threshold", f"{t_slider:.2f}")
    c2.metric("TP (caught churners)", int(r["tp"]))
    c3.metric("FP (false alarms)", int(r["fp"]))
    c4.metric("FN (missed churners)", int(r["fn"]))
