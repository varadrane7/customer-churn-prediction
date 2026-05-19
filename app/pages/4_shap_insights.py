"""Page 4 — SHAP Insights: global importance + individual waterfall."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import get_data
from src.utils import load_shap_values
from src.evaluation import plot_shap_bar, plot_shap_waterfall

st.title("🧠 SHAP Insights")

RANDOM_STATE = 42


@st.cache_resource
def load_shap():
    return load_shap_values()


@st.cache_data
def load_test_ids():
    X, y = get_data()
    _, X_test, _, y_test = __import__("sklearn.model_selection", fromlist=["train_test_split"]).train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


try:
    shap_data = load_shap()
except FileNotFoundError:
    st.error("SHAP values not found. Run `python -m src.evaluation` first.")
    st.stop()

# ── Global Feature Importance ─────────────────────────────────────────────
st.subheader("Global Feature Importance")
top_n = st.slider("Top N features", 5, 30, 15)
fig_bar = plot_shap_bar(shap_data, top_n=top_n)
st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# ── Beeswarm Summary ──────────────────────────────────────────────────────
st.subheader("SHAP Value Distribution (Beeswarm)")
sv = shap_data["shap_values"]
names = shap_data["feature_names"]

mean_abs = np.abs(sv).mean(axis=0)
top_idx = np.argsort(mean_abs)[-top_n:][::-1]

import plotly.graph_objects as go
fig_bee = go.Figure()
for i in top_idx:
    fig_bee.add_trace(go.Box(
        x=sv[:, i],
        name=names[i],
        orientation="h",
        boxpoints=False,
    ))
fig_bee.update_layout(
    title=f"SHAP Distribution — Top {top_n} Features",
    xaxis_title="SHAP Value",
    template="plotly_white",
    showlegend=False,
    height=max(400, top_n * 28),
)
st.plotly_chart(fig_bee, use_container_width=True)

st.divider()

# ── Individual Waterfall ──────────────────────────────────────────────────
st.subheader("Individual Customer Explanation")

n_samples = shap_data["shap_values"].shape[0]
sample_idx = st.number_input("Customer index (0–{})".format(n_samples - 1),
                              min_value=0, max_value=n_samples - 1, value=0)

fig_wf = plot_shap_waterfall(shap_data, sample_idx=int(sample_idx))
st.plotly_chart(fig_wf, use_container_width=True)

ev = float(shap_data["expected_value"])
pred_log_odds = ev + shap_data["shap_values"][int(sample_idx)].sum()
pred_prob = 1 / (1 + np.exp(-pred_log_odds)) if abs(pred_log_odds) < 20 else (1 if pred_log_odds > 0 else 0)
st.metric("Predicted Churn Probability", f"{pred_prob:.1%}")
