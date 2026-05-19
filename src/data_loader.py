"""Load, validate, and clean the Extended IBM Telco Churn dataset."""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_PATH = Path(__file__).parent.parent / "data" / "processed"

# Columns derived from the target — EDA only, never in feature matrix
LEAKAGE_COLS = ["Churn Score", "Churn Reason", "CLTV"]

# Columns to drop before modeling (identifiers / redundant)
DROP_COLS = ["CustomerID", "Count", "Country", "Lat Long"]

TARGET_COL = "Churn Value"

EXPECTED_MIN_COLS = 30  # extended dataset has ~33


def _find_data_file(directory: Path) -> Path:
    for pattern in ("*.csv", "*.xlsx", "*.xls"):
        files = list(directory.glob(pattern))
        if files:
            return files[0]
    raise FileNotFoundError(f"No CSV or Excel file found in {directory}")


def load_raw(path: Path | None = None) -> pd.DataFrame:
    data_path = path or _find_data_file(RAW_PATH)
    if data_path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(data_path)
    else:
        df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    if len(df.columns) < EXPECTED_MIN_COLS:
        raise ValueError(
            f"Expected >={EXPECTED_MIN_COLS} columns, got {len(df.columns)}. "
            "Make sure the extended Telco CSV is in data/raw/."
        )

    # TotalCharges: whitespace strings → float; tenure=0 → 0
    df["Total Charges"] = pd.to_numeric(df["Total Charges"].astype(str).str.strip(), errors="coerce")
    df.loc[df["Tenure Months"] == 0, "Total Charges"] = df.loc[df["Tenure Months"] == 0, "Total Charges"].fillna(0)
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Drop pure identifier / geo-redundant cols that exist
    to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=to_drop)

    # Normalize column names: strip whitespace
    df.columns = df.columns.str.strip()

    # Binary target: ensure it exists
    if TARGET_COL not in df.columns:
        if "Churn Label" in df.columns:
            df[TARGET_COL] = (df["Churn Label"].str.strip().str.lower() == "yes").astype(int)
        else:
            raise KeyError("Neither 'Churn Value' nor 'Churn Label' found in dataset.")

    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


def save_parquet(df: pd.DataFrame) -> Path:
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_PATH / "telco_clean.parquet"
    df.to_parquet(out, index=False)
    return out


def get_data(path: Path | None = None, save: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) ready for feature engineering.

    Leakage columns are excluded from X but the full cleaned df is saved to parquet
    (including them) so EDA can access them.
    """
    df = load_raw(path)
    df = clean(df)

    if save:
        save_parquet(df)

    y = df[TARGET_COL]

    leakage_present = [c for c in LEAKAGE_COLS if c in df.columns]
    churn_label = [c for c in ["Churn Label"] if c in df.columns]
    X = df.drop(columns=[TARGET_COL] + leakage_present + churn_label)

    return X, y


def load_clean_parquet() -> pd.DataFrame:
    """Load the saved clean parquet (includes leakage cols for EDA)."""
    p = PROCESSED_PATH / "telco_clean.parquet"
    if not p.exists():
        raise FileNotFoundError("Run get_data() first to generate the parquet.")
    return pd.read_parquet(p)
