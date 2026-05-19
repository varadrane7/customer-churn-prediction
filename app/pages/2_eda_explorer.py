"""Page 2 — Interactive EDA Explorer."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_clean_parquet

st.title("🔍 EDA Explorer")


@st.cache_data
def load_data():
    return load_clean_parquet()


try:
    df = load_data()
except FileNotFoundError:
    st.error("Data not found. Run training pipeline first.")
    st.stop()

churn_col = "Churn Value"

# ── Sidebar Filters ────────────────────────────────────────────────────────
st.sidebar.header("Filters")

filtered = df.copy()

if "Contract" in df.columns:
    contracts = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
    sel_contract = st.sidebar.selectbox("Contract Type", contracts)
    if sel_contract != "All":
        filtered = filtered[filtered["Contract"] == sel_contract]

if "gender" in df.columns or "Gender" in df.columns:
    gcol = "gender" if "gender" in df.columns else "Gender"
    genders = ["All"] + sorted(df[gcol].dropna().unique().tolist())
    sel_gender = st.sidebar.selectbox("Gender", genders)
    if sel_gender != "All":
        filtered = filtered[filtered[gcol] == sel_gender]

if "Senior Citizen" in df.columns:
    senior_opts = ["All", "Senior", "Non-Senior"]
    sel_senior = st.sidebar.selectbox("Senior Citizen", senior_opts)
    if sel_senior == "Senior":
        filtered = filtered[filtered["Senior Citizen"] == 1]
    elif sel_senior == "Non-Senior":
        filtered = filtered[filtered["Senior Citizen"] == 0]

if "Internet Service" in df.columns:
    isps = ["All"] + sorted(df["Internet Service"].dropna().unique().tolist())
    sel_isp = st.sidebar.selectbox("Internet Service", isps)
    if sel_isp != "All":
        filtered = filtered[filtered["Internet Service"] == sel_isp]

st.caption(f"Showing {len(filtered):,} customers (filtered from {len(df):,})")

st.divider()

# ── Numeric Distribution Overlay ────────────────────────────────────────────
st.subheader("Numeric Feature Distribution by Churn")

num_cols = filtered.select_dtypes(include="number").drop(columns=[churn_col], errors="ignore").columns.tolist()
sel_num = st.selectbox("Select numeric feature", num_cols, index=num_cols.index("Monthly Charges") if "Monthly Charges" in num_cols else 0)

fig = go.Figure()
for label, val in [(0, "Retained"), (1, "Churned")]:
    subset = filtered[filtered[churn_col] == label][sel_num].dropna()
    fig.add_trace(go.Histogram(x=subset, name=val, opacity=0.6, histnorm="probability density"))
fig.update_layout(
    barmode="overlay",
    title=f"{sel_num} Distribution — Churned vs. Retained",
    xaxis_title=sel_num,
    yaxis_title="Density",
    template="plotly_white",
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Categorical Breakdown ────────────────────────────────────────────────────
st.subheader("Categorical Feature — Churn Rate")

cat_cols = [c for c in filtered.select_dtypes(include="object").columns
            if filtered[c].nunique() <= 20]
if cat_cols:
    sel_cat = st.selectbox("Select categorical feature", cat_cols,
                           index=cat_cols.index("Contract") if "Contract" in cat_cols else 0)
    grp = filtered.groupby(sel_cat)[churn_col].agg(["mean", "count"]).reset_index()
    grp.columns = [sel_cat, "Churn Rate", "Count"]

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(grp, x=sel_cat, y="Churn Rate", text_auto=".1%",
                     title=f"Churn Rate by {sel_cat}",
                     color="Churn Rate", color_continuous_scale="Reds",
                     template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(grp, x=sel_cat, y="Count",
                     title=f"Customer Count by {sel_cat}",
                     template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
