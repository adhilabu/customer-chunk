"""
Unit tests for _preprocess_telco() and get_dataset_info().
"""
import pandas as pd
import numpy as np
import pytest

from app.ml.preprocessing import _preprocess_telco, get_dataset_info


def _sample_df(**overrides):
    base = {
        "customerID": ["0001", "0002", "0003"],
        "gender": ["Male", "Female", "Male"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "Yes"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [12, 3, 60],
        "PhoneService": ["Yes", "Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["Yes", "No", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No internet service"],
        "DeviceProtection": ["Yes", "No", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
        "Contract": ["Month-to-month", "Two year", "One year"],
        "PaperlessBilling": ["Yes", "No", "Yes"],
        "PaymentMethod": ["Electronic check", "Credit card (automatic)", "Bank transfer (automatic)"],
        "MonthlyCharges": [55.0, 89.5, 30.0],
        "TotalCharges": ["660.0", " ", "1800.0"],  # space simulates new customer
        "Churn": ["No", "Yes", "No"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


class TestPreprocessTelco:
    def test_drops_customer_id(self):
        df_raw = _sample_df()
        df, inputs, targets = _preprocess_telco(df_raw)
        assert "customerID" not in df.columns
        assert "customerID" not in inputs

    def test_target_in_targets_not_inputs(self):
        df_raw = _sample_df()
        df, inputs, targets = _preprocess_telco(df_raw)
        assert targets == ["Churn"]
        assert "Churn" not in inputs

    def test_total_charges_coerced(self):
        df_raw = _sample_df()
        df, _, _ = _preprocess_telco(df_raw)
        assert df["TotalCharges"].dtype in [np.float64, float]
        # Space → NaN → 0.0
        assert df.loc[df.index[1], "TotalCharges"] == 0.0

    def test_total_charges_valid_kept(self):
        df_raw = _sample_df()
        df, _, _ = _preprocess_telco(df_raw)
        assert df.loc[df.index[0], "TotalCharges"] == pytest.approx(660.0)
        assert df.loc[df.index[2], "TotalCharges"] == pytest.approx(1800.0)

    def test_no_nan_after_preprocess(self):
        df_raw = _sample_df()
        df, inputs, _ = _preprocess_telco(df_raw)
        numeric_df = df[inputs].select_dtypes(include=[np.number])
        assert numeric_df.isnull().sum().sum() == 0

    def test_raises_without_churn_column(self):
        df_raw = _sample_df()
        df_raw = df_raw.drop(columns=["Churn"])
        with pytest.raises(ValueError, match="'Churn'"):
            _preprocess_telco(df_raw)

    def test_idempotent_without_customer_id(self):
        """Already-dropped customerID should not cause errors."""
        df_raw = _sample_df()
        df_raw = df_raw.drop(columns=["customerID"])
        df, inputs, targets = _preprocess_telco(df_raw)
        assert targets == ["Churn"]


class TestGetDatasetInfo:
    def test_basic_info(self):
        df_raw = _sample_df()
        df, _, _ = _preprocess_telco(df_raw)
        info = get_dataset_info(df)
        assert info["rows"] == 3
        assert info["churn_distribution"]["Yes"] == 1
        assert info["churn_distribution"]["No"] == 2
        assert 0 <= info["churn_rate_pct"] <= 100
