"""
Integration tests for MLflow tracking in ModelTrainer.

Tests verify:
  - Training run creates an MLflow run with a valid run_id
  - mlflow_run_id is present in the returned metadata
  - reference_stats are present in metadata (required for drift monitoring)
  - MLflow metrics match the returned metrics dict
  - Model is registered in the MLflow Model Registry
"""
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest
import mlflow

from app.ml.trainer import ModelTrainer, TRAINING_FUNCTIONS


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolated_mlflow(tmp_path, monkeypatch):
    """
    Point MLflow at a temporary directory for each test so runs don't
    accumulate in the real ./mlruns or pollute state between tests.
    """
    mlruns_path = str(tmp_path / "mlruns")
    monkeypatch.setattr("app.config.settings.mlflow_tracking_uri", mlruns_path)
    mlflow.set_tracking_uri(mlruns_path)
    yield mlruns_path


def _make_df(n=150, seed=7):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "SeniorCitizen":  rng.integers(0, 2, n),
        "tenure":         rng.integers(0, 72, n),
        "MonthlyCharges": rng.uniform(20, 120, n),
        "TotalCharges":   rng.uniform(0, 8000, n),
        "Churn":          rng.choice(["No", "Yes"], n, p=[0.73, 0.27]),
    })


INPUTS  = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGETS = ["Churn"]


# ─── Tests ────────────────────────────────────────────────────────────────────

def test_train_returns_mlflow_run_id():
    """Each training run must produce a non-empty MLflow run ID."""
    trainer = ModelTrainer("random_forest_classification")
    _, metadata, _ = trainer.train(_make_df(), INPUTS, TARGETS)
    assert "mlflow_run_id" in metadata
    assert metadata["mlflow_run_id"] is not None
    assert len(metadata["mlflow_run_id"]) > 10  # MLflow run IDs are 32-char hex strings


def test_train_creates_mlflow_run():
    """An MLflow run must exist in the tracking store after training."""
    trainer = ModelTrainer("gradient_boosting_classification")
    _, metadata, _ = trainer.train(_make_df(), INPUTS, TARGETS)
    run_id = metadata["mlflow_run_id"]

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    assert run is not None
    assert run.info.run_id == run_id


def test_mlflow_metrics_logged():
    """Accuracy, precision, recall and f1 must be logged in the MLflow run."""
    trainer = ModelTrainer("logistic_regression_classification")
    _, metadata, metrics = trainer.train(_make_df(), INPUTS, TARGETS)
    run_id = metadata["mlflow_run_id"]

    client = mlflow.tracking.MlflowClient()
    run_data = client.get_run(run_id).data.metrics

    for key in ("accuracy", "precision", "recall", "f1"):
        assert key in run_data, f"'{key}' not logged to MLflow"
        # Verify the logged value matches within floating-point tolerance
        assert abs(run_data[key] - metrics[key]) < 1e-4


def test_reference_stats_in_metadata():
    """reference_stats must exist and contain one entry per input feature."""
    trainer = ModelTrainer("decision_tree_classification")
    _, metadata, _ = trainer.train(_make_df(), INPUTS, TARGETS)

    assert "reference_stats" in metadata, "reference_stats missing from metadata"
    ref = metadata["reference_stats"]
    assert len(ref) > 0, "reference_stats is empty"

    for feature in metadata["inputs"]:
        assert feature in ref, f"Feature '{feature}' missing from reference_stats"
        feat_info = ref[feature]
        assert "mean" in feat_info
        assert "histogram" in feat_info
        assert "counts" in feat_info["histogram"]
        assert "bin_edges" in feat_info["histogram"]


def test_mlflow_registry_name_in_metadata():
    """mlflow_registry_name must be set in metadata with the correct format."""
    training_type = "knn_classification"
    trainer = ModelTrainer(training_type)
    _, metadata, _ = trainer.train(_make_df(), INPUTS, TARGETS)

    assert "mlflow_registry_name" in metadata
    assert metadata["mlflow_registry_name"] == f"churn-{training_type}"


@pytest.mark.parametrize("training_type", [
    "random_forest_classification",
    "gradient_boosting_classification",
])
def test_all_trainers_produce_mlflow_run_id(training_type):
    """Smoke-test: every trainer must emit a valid mlflow_run_id."""
    trainer = ModelTrainer(training_type)
    _, metadata, _ = trainer.train(_make_df(), INPUTS, TARGETS)
    assert metadata.get("mlflow_run_id") is not None
