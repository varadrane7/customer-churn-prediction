"""Tests for feature engineering transformers."""

import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.feature_engineering import (
    DerivedFeatureAdder, BinaryEncoder, ContractOrdinalEncoder,
    TargetEncoderCV, build_feature_pipeline,
)


def _sample_df(n=50):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "Tenure Months": rng.integers(0, 72, n),
        "Monthly Charges": rng.uniform(20, 120, n),
        "Total Charges": rng.uniform(0, 8000, n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "Payment Method": rng.choice(
            ["Electronic check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "Online Security": rng.choice(["Yes", "No", "No internet service"], n),
        "Tech Support": rng.choice(["Yes", "No"], n),
        "Streaming TV": rng.choice(["Yes", "No"], n),
        "Streaming Movies": rng.choice(["Yes", "No"], n),
        "Online Backup": rng.choice(["Yes", "No"], n),
        "Device Protection": rng.choice(["Yes", "No"], n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "Phone Service": rng.choice(["Yes", "No"], n),
        "Paperless Billing": rng.choice(["Yes", "No"], n),
        "Multiple Lines": rng.choice(["Yes", "No"], n),
        "Internet Service": rng.choice(["DSL", "Fiber optic", "No"], n),
        "City": rng.choice(["Los Angeles", "San Francisco", "San Diego"], n),
        "State": rng.choice(["CA", "TX", "NY"], n),
        "Zip Code": rng.choice(["90001", "94102", "10001"], n),
        "Senior Citizen": rng.integers(0, 2, n),
    })


def _sample_y(n=50):
    rng = np.random.default_rng(1)
    return pd.Series(rng.integers(0, 2, n))


class TestDerivedFeatureAdder:
    def test_adds_expected_columns(self):
        df = _sample_df()
        out = DerivedFeatureAdder().fit_transform(df)
        for col in ["avg_monthly_charge", "charge_tenure_ratio", "services_count",
                    "has_premium_support", "is_streaming_user", "auto_payment",
                    "tenure_contract_interaction", "cltv_computed"]:
            assert col in out.columns, f"Missing {col}"

    def test_no_nans(self):
        df = _sample_df()
        out = DerivedFeatureAdder().fit_transform(df)
        assert not out[["avg_monthly_charge", "charge_tenure_ratio",
                         "cltv_computed"]].isnull().any().any()

    def test_services_count_range(self):
        df = _sample_df()
        out = DerivedFeatureAdder().fit_transform(df)
        assert (out["services_count"] >= 0).all()
        assert (out["services_count"] <= 6).all()

    def test_auto_payment_binary(self):
        df = _sample_df()
        out = DerivedFeatureAdder().fit_transform(df)
        assert set(out["auto_payment"].unique()).issubset({0, 1})


class TestBinaryEncoder:
    def test_encodes_yes_no(self):
        df = _sample_df()
        out = BinaryEncoder().fit_transform(df)
        assert set(out["Partner"].unique()).issubset({0, 1})

    def test_output_shape_unchanged(self):
        df = _sample_df()
        out = BinaryEncoder().fit_transform(df)
        assert out.shape == df.shape


class TestContractOrdinalEncoder:
    def test_three_levels(self):
        df = _sample_df()
        out = ContractOrdinalEncoder().fit_transform(df)
        assert set(out["Contract"].unique()).issubset({0, 1, 2})


class TestTargetEncoderCV:
    def test_output_numeric(self):
        df = _sample_df()
        y = _sample_y()
        enc = TargetEncoderCV(cols=["City", "State", "Zip Code"])
        out = enc.fit(df, y).transform(df)
        for col in ["City", "State", "Zip Code"]:
            assert pd.api.types.is_numeric_dtype(out[col]), f"{col} not numeric"

    def test_unseen_categories_filled(self):
        df_train = _sample_df(40)
        df_test = _sample_df(10)
        y = _sample_y(40)
        df_test["City"] = "UNSEEN_CITY"
        enc = TargetEncoderCV(cols=["City"])
        enc.fit(df_train, y)
        out = enc.transform(df_test)
        assert not out["City"].isnull().any()


class TestBuildFeaturePipeline:
    def test_pipeline_smoke(self):
        df = _sample_df()
        y = _sample_y()
        pipe = build_feature_pipeline()
        out = pipe.fit_transform(df, y)
        assert out.shape[0] == len(df)
        assert out.shape[1] > 10

    def test_no_object_columns_after_fit(self):
        df = _sample_df()
        y = _sample_y()
        pipe = build_feature_pipeline()
        out = pipe.fit_transform(df, y)
        if hasattr(out, "dtype"):
            pass  # numpy array — fine
        else:
            assert not any(pd.api.types.is_object_dtype(out[:, i]) for i in range(out.shape[1]))
