"""Feature engineering: derived features, encoding, sklearn Pipeline."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# Contract ordinal mapping
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]

# Columns present in extended Telco that need target encoding (high cardinality)
GEO_COLS = ["City", "State", "Zip Code"]

# Binary yes/no service columns for services_count
SERVICE_COLS = [
    "Online Security", "Online Backup", "Device Protection",
    "Tech Support", "Streaming TV", "Streaming Movies",
]

BINARY_YES_NO = [
    "Partner", "Dependents", "Phone Service", "Paperless Billing",
    "Online Security", "Online Backup", "Device Protection",
    "Tech Support", "Streaming TV", "Streaming Movies", "Multiple Lines",
]


class DerivedFeatureAdder(BaseEstimator, TransformerMixin):
    """Add engineered columns before encoding."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        tenure = df.get("Tenure Months", pd.Series(np.zeros(len(df)), index=df.index))
        monthly = df.get("Monthly Charges", pd.Series(np.zeros(len(df)), index=df.index))
        total = df.get("Total Charges", pd.Series(np.zeros(len(df)), index=df.index))

        df["avg_monthly_charge"] = total / (tenure.clip(lower=1))
        df["charge_tenure_ratio"] = monthly / (tenure + 1)

        # services_count: count "Yes" across service cols that exist
        svc_cols = [c for c in SERVICE_COLS if c in df.columns]
        if svc_cols:
            svc_df = df[svc_cols].apply(lambda s: (s.str.strip().str.lower() == "yes").astype(int))
            df["services_count"] = svc_df.sum(axis=1)
        else:
            df["services_count"] = 0

        def _is_yes(col):
            if col not in df.columns:
                return pd.Series(0, index=df.index)
            return (df[col].astype(str).str.strip().str.lower() == "yes").astype(int)

        df["has_premium_support"] = ((_is_yes("Online Security") + _is_yes("Tech Support")) > 0).astype(int)
        df["is_streaming_user"] = ((_is_yes("Streaming TV") + _is_yes("Streaming Movies")) > 0).astype(int)

        if "Payment Method" in df.columns:
            df["auto_payment"] = df["Payment Method"].str.lower().str.contains("automatic", na=False).astype(int)
        else:
            df["auto_payment"] = 0

        # contract_encoded proxy for interaction (before ordinal encoder runs)
        contract_map = {"month-to-month": 0, "one year": 1, "two year": 2}
        if "Contract" in df.columns:
            contract_num = df["Contract"].str.strip().str.lower().map(contract_map).fillna(0)
        else:
            contract_num = pd.Series(0, index=df.index)
        df["tenure_contract_interaction"] = tenure * contract_num

        df["cltv_computed"] = monthly * tenure

        return df


class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Encode Yes/No columns to 1/0."""

    def __init__(self, cols=None):
        self.cols = cols or BINARY_YES_NO

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.cols:
            if col in df.columns:
                df[col] = (df[col].astype(str).str.strip().str.lower() == "yes").astype(int)
        return df


class TargetEncoderCV(BaseEstimator, TransformerMixin):
    """Simple leave-one-out target encoding for high-cardinality categoricals.

    At inference time uses the stored mean map.
    """

    def __init__(self, cols=None, smoothing=10):
        self.cols = cols or GEO_COLS
        self.smoothing = smoothing
        self.global_mean_ = None
        self.maps_ = {}

    def fit(self, X, y):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.global_mean_ = float(np.mean(y))
        for col in self.cols:
            if col not in df.columns:
                continue
            tmp = pd.DataFrame({"cat": df[col].astype(str), "y": np.array(y)})
            stats = tmp.groupby("cat")["y"].agg(["count", "mean"])
            smoothed = (stats["count"] * stats["mean"] + self.smoothing * self.global_mean_) / (
                stats["count"] + self.smoothing
            )
            self.maps_[col] = smoothed.to_dict()
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in self.cols:
            if col not in df.columns:
                continue
            df[col] = df[col].astype(str).map(self.maps_.get(col, {})).fillna(self.global_mean_)
        return df


class ContractOrdinalEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        mapping = {"month-to-month": 0, "one year": 1, "two year": 2}
        if "Contract" in df.columns:
            df["Contract"] = df["Contract"].str.strip().str.lower().map(mapping).fillna(0).astype(int)
        return df


class DropRemainingCategoricals(BaseEstimator, TransformerMixin):
    """Drop any remaining object columns that weren't explicitly handled."""

    def fit(self, X, y=None):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.drop_cols_ = list(df.select_dtypes(include="object").columns)
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return df.drop(columns=[c for c in self.drop_cols_ if c in df.columns])


class ToFloat(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
            except Exception:
                pass
        return df


def build_feature_pipeline(geo_cols=None) -> Pipeline:
    """Return unfitted feature pipeline (call .fit(X, y) before transform)."""
    return Pipeline(
        steps=[
            ("derive", DerivedFeatureAdder()),
            ("binary_encode", BinaryEncoder()),
            ("contract_encode", ContractOrdinalEncoder()),
            ("target_encode_geo", TargetEncoderCV(cols=geo_cols or GEO_COLS)),
            ("drop_cats", DropRemainingCategoricals()),
            ("to_float", ToFloat()),
            ("scaler", StandardScaler()),
        ]
    )
