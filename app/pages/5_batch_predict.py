"""Page 5 — Batch Predict: CSV upload → scored download."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import io
import streamlit as st
import pandas as pd
import numpy as np

from src.utils import load_best_pipeline, load_experiment_log

st.title("🎯 Batch Predict")
st.markdown("Upload a CSV with the same columns as the training data. The model will score each row.")


@st.cache_resource
def load_pipeline():
    return load_best_pipeline()


@st.cache_data
def load_threshold():
    try:
        log = load_experiment_log()
        best = log.get("best_model", "")
        return log.get(best, {}).get("optimal_threshold", 0.5)
    except Exception:
        return 0.5


try:
    pipeline = load_pipeline()
    threshold = load_threshold()
except FileNotFoundError as e:
    st.error(f"Model not found: {e}. Run `make train` first.")
    st.stop()


def risk_label(prob: float, t: float) -> str:
    if prob >= max(t + 0.15, 0.75):
        return "🔴 High"
    if prob >= t:
        return "🟡 Medium"
    return "🟢 Low"


uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    df_input = pd.read_csv(uploaded)
    st.write(f"Loaded {len(df_input):,} rows × {len(df_input.columns)} columns")

    with st.spinner("Running predictions..."):
        try:
            probas = pipeline.predict_proba(df_input)[:, 1]
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    t_val = st.slider("Churn threshold", 0.0, 1.0, float(threshold), 0.01,
                      help="Customers above threshold are flagged as churners.")

    df_out = df_input.copy()
    df_out["Churn Probability"] = probas.round(4)
    df_out["Churn Predicted"] = (probas >= t_val).astype(int)
    df_out["Risk Level"] = [risk_label(p, t_val) for p in probas]

    st.subheader("Scored Results")
    st.dataframe(
        df_out[["Churn Probability", "Churn Predicted", "Risk Level"] + list(df_input.columns)],
        use_container_width=True,
    )

    flagged = int((probas >= t_val).sum())
    st.info(f"**{flagged:,}** customers flagged for churn at threshold {t_val:.2f} "
            f"({flagged / len(df_input):.1%} of uploaded batch)")

    csv_bytes = df_out.to_csv(index=False).encode()
    st.download_button(
        label="Download Scored CSV",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
    )
else:
    st.info("Upload a CSV file to get predictions.")

    st.subheader("Expected Input Columns (sample)")
    sample_cols = [
        "Tenure Months", "Monthly Charges", "Total Charges", "Contract",
        "Payment Method", "Internet Service", "Online Security", "Tech Support",
        "Streaming TV", "Streaming Movies", "Senior Citizen",
    ]
    st.code(", ".join(sample_cols))
