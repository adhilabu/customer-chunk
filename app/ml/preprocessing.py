"""
Preprocessing pipeline for the Kaggle Telco Customer Churn dataset.

Reference: app/api/routes/datasets.py → _preprocess_telco() from Algos.ai docs.
"""
import logging
from typing import Tuple, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _preprocess_telco(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Preprocess the raw Telco CSV.

    Steps:
      1. Drop customerID — identifier, no predictive value.
      2. Coerce TotalCharges to float — stored as string in Kaggle CSV;
         new customers have a space " " which becomes NaN → filled with 0.0
      3. Split into features (inputs) vs target.

    Returns:
        (df, inputs, targets)
    """
    logger.info("Starting Telco preprocessing. Shape: %s", df.shape)

    # 1. Drop identifier
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        logger.debug("Dropped customerID column")

    # 2. Coerce TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        logger.debug("Coerced TotalCharges to numeric, NaN → 0.0")

    # 3. Categorical Encoding (One-Hot Encoding)
    # Identify categorical columns (object type) excluding the target 'Churn'
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if "Churn" in categorical_cols:
        categorical_cols.remove("Churn")

    if categorical_cols:
        logger.debug("One-hot encoding columns: %s", categorical_cols)
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        # Convert boolean resulting columns to int (0/1) for better compatibility
        for col in df.columns:
            if df[col].dtype == "bool":
                df[col] = df[col].astype(int)

    # 4. Split features / target
    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' column as the target.")

    inputs = [c for c in df.columns if c != "Churn"]
    targets = ["Churn"]

    logger.info(
        "Preprocessing complete. inputs=%d cols, target=%s", len(inputs), targets
    )
    return df, inputs, targets


def get_dataset_info(df: pd.DataFrame) -> dict:
    """Return summary statistics useful for logging and the API response."""
    churn_counts = df["Churn"].value_counts().to_dict() if "Churn" in df.columns else {}
    total = len(df)
    return {
        "rows": total,
        "columns": len(df.columns),
        "churn_distribution": churn_counts,
        "churn_rate_pct": round(
            (churn_counts.get("Yes", 0) / total) * 100, 2
        ) if total > 0 else 0,
        "missing_values": int(df.isnull().sum().sum()),
    }
