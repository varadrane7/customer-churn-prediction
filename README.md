# Customer Churn Prediction

End-to-end ML pipeline predicting customer churn on the Extended IBM Telco dataset (~33 columns). Covers EDA, feature engineering, model comparison, SHAP explainability, and an interactive Streamlit dashboard.

> **Dataset Credit:** The Extended IBM Telco Customer Churn dataset used in this project is sourced from [Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset).

## Architecture

```mermaid
flowchart TD
    A["Extended Telco CSV\n(~33 cols, data/raw/)"] --> B["data_loader.py\nValidation + Cleaning"]
    B --> C["data/processed/\ntelco_clean.parquet"]
    C --> D["feature_engineering.py\nQuantile tenure bins, CLTV,\nderived ratios, ordinal encoding"]
    D --> E["Feature Matrix (X, y)"]
    E --> F["model_training.py\nLR / RF / LightGBM / XGBoost\nStratified 5-Fold + SMOTE + RandomizedSearchCV"]
    F --> G["models/best_pipeline.joblib"]
    G --> H["evaluation.py\nROC-AUC, PR, CM, Cost Analysis, SHAP"]
    G --> I["Streamlit Dashboard\napp/streamlit_app.py"]
```

## Quickstart

```bash
# 1. Clone and enter
git clone <repo-url> && cd customer-churn-prediction

# 2. Place extended Telco CSV in data/raw/
#    (IBM Telco ~33 cols with City, State, Churn Score, CLTV, Churn Reason)

# 3. Set up environment
make setup

# 4. Train all models
make train

# 5. Generate evaluation plots + SHAP
make evaluate

# 6. Launch dashboard
make dashboard
# → http://localhost:8501
```

Or run everything in one shot:
```bash
make all
```

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data | pandas, pyarrow |
| Feature Eng | scikit-learn, category-encoders |
| Imbalance | imbalanced-learn (SMOTE) |
| Models | Logistic Regression, Random Forest, LightGBM, XGBoost |
| Explainability | SHAP |
| EDA | ydata-profiling, Plotly |
| Dashboard | Streamlit 1.36+ |
| Infra | Docker, Make |

## Results

| Model | ROC-AUC | F1 | Precision | Recall |
|-------|---------|-----|-----------|--------|
| XGBoost | — | — | — | — |
| LightGBM | — | — | — | — |
| Random Forest | — | — | — | — |
| Logistic Regression | — | — | — | — |

*(Fill in after running `make train`)*

## Dashboard Pages

1. **Overview** — KPI cards + geographic churn heatmap
2. **EDA Explorer** — interactive filters, distribution overlays, categorical breakdowns
3. **Model Performance** — ROC/PR curves, confusion matrix, cost-sensitive threshold slider
4. **SHAP Insights** — global feature importance, beeswarm, per-customer waterfall
5. **Batch Predict** — upload CSV, get scored output with risk levels, download results

## Project Structure

```
data/raw/          — bundled Telco CSV
src/               — data_loader, feature_engineering, model_training, evaluation, utils
notebooks/         — 01_eda.ipynb (Colab-ready)
app/               — Streamlit entry + 5 pages
models/            — trained pipelines + experiment_log.json (gitignored)
reports/figures/   — evaluation plots
tests/             — pytest: feature engineering + pipeline smoke
```

## Leakage Warning

The extended dataset includes `Churn Score` and `Churn Reason` which are derived from the target.
These are **excluded from the feature matrix** and used for EDA only. See `src/data_loader.py`.
