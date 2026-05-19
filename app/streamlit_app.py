"""Streamlit dashboard entry point."""

import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

pages = [
    st.Page("pages/1_overview.py", title="Overview", icon="📊"),
    st.Page("pages/2_eda_explorer.py", title="EDA Explorer", icon="🔍"),
    st.Page("pages/3_model_performance.py", title="Model Performance", icon="🤖"),
    st.Page("pages/4_shap_insights.py", title="SHAP Insights", icon="🧠"),
    st.Page("pages/5_batch_predict.py", title="Batch Predict", icon="🎯"),
]

pg = st.navigation(pages)
pg.run()
