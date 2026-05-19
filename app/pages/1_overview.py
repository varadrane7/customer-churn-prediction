"""Page 1 — Overview KPIs and geographic heatmap."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_clean_parquet

st.title("📊 Overview")


@st.cache_data
def load_data():
    return load_clean_parquet()


try:
    df = load_data()
except FileNotFoundError:
    st.error("Data not found. Run `make train` or `python -m src.data_loader` first.")
    st.stop()

churn_col = "Churn Value"
churned = df[df[churn_col] == 1]
retained = df[df[churn_col] == 0]

# ── KPI Cards ────────────────────────────────────────────────────────────
total = len(df)
churn_rate = df[churn_col].mean()
avg_tenure = df["Tenure Months"].mean() if "Tenure Months" in df.columns else 0
avg_monthly = df["Monthly Charges"].mean() if "Monthly Charges" in df.columns else 0
revenue_at_risk = churned["Monthly Charges"].sum() if "Monthly Charges" in df.columns else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Customers", f"{total:,}")
c2.metric("Churn Rate", f"{churn_rate:.1%}")
c3.metric("Avg Tenure (mo)", f"{avg_tenure:.1f}")
c4.metric("Avg Monthly Charge", f"${avg_monthly:.2f}")
c5.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.0f}")

st.divider()

# ── Churn by Contract / Payment ──────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    if "Contract" in df.columns:
        grp = df.groupby("Contract")[churn_col].mean().reset_index()
        grp.columns = ["Contract", "Churn Rate"]
        fig = px.bar(grp, x="Contract", y="Churn Rate", title="Churn Rate by Contract Type",
                     text_auto=".1%", template="plotly_white",
                     color="Churn Rate", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    if "Payment Method" in df.columns:
        grp = df.groupby("Payment Method")[churn_col].mean().reset_index()
        grp.columns = ["Payment Method", "Churn Rate"]
        fig = px.bar(grp, x="Churn Rate", y="Payment Method", orientation="h",
                     title="Churn Rate by Payment Method",
                     text_auto=".1%", template="plotly_white",
                     color="Churn Rate", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

# ── Geographic Heatmap ────────────────────────────────────────────────────
if "State" in df.columns:
    st.subheader("Churn Rate by State")
    geo = df.groupby("State")[churn_col].mean().reset_index()
    geo.columns = ["State", "Churn Rate"]
    fig = px.choropleth(
        geo,
        locations="State",
        locationmode="USA-states",
        color="Churn Rate",
        scope="usa",
        color_continuous_scale="Reds",
        title="Churn Rate by State",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)
elif "City" in df.columns:
    st.subheader("Top 20 Cities by Churn Rate")
    geo = df.groupby("City").agg(churn_rate=(churn_col, "mean"), count=(churn_col, "count")).reset_index()
    geo = geo[geo["count"] >= 10].nlargest(20, "churn_rate")
    fig = px.bar(geo, x="churn_rate", y="City", orientation="h",
                 title="Top 20 Cities by Churn Rate", template="plotly_white",
                 text_auto=".1%")
    st.plotly_chart(fig, use_container_width=True)
