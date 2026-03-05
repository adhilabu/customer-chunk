"""
Unit tests for ModelTrainer — all 6 classifiers trained on a small
synthetic DataFrame so tests run fast without the full Kaggle dataset.
"""
import pandas as pd
import numpy as np
import pytest

from app.ml.trainer import ModelTrainer, TRAINING_FUNCTIONS


def _make_df(n=120, seed=42):
    """Synthetic Telco-like DataFrame with 4 numeric features + binary target."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "SeniorCitizen":  rng.integers(0, 2, n),
        "tenure":         rng.integers(0, 72, n),
        "MonthlyCharges": rng.uniform(20, 120, n),
        "TotalCharges":   rng.uniform(0, 8000, n),
        "Churn":          rng.choice(["No", "Yes"], n, p=[0.73, 0.27]),
    })
    return df


INPUTS  = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
TARGETS = ["Churn"]


@pytest.mark.parametrize("training_type", list(TRAINING_FUNCTIONS.keys()))
class TestModelTrainer:
    def test_train_returns_three_values(self, training_type):
        df = _make_df()
        trainer = ModelTrainer(training_type)
        result = trainer.train(df, INPUTS, TARGETS)
        assert len(result) == 3

    def test_metrics_keys_present(self, training_type):
        df = _make_df()
        trainer = ModelTrainer(training_type)
        _, _, metrics = trainer.train(df, INPUTS, TARGETS)
        for key in ("accuracy", "precision", "recall", "f1", "confusion_matrix"):
            assert key in metrics, f"Missing key '{key}' for {training_type}"

    def test_accuracy_in_valid_range(self, training_type):
        df = _make_df()
        trainer = ModelTrainer(training_type)
        _, _, metrics = trainer.train(df, INPUTS, TARGETS)
        assert 0.0 <= metrics["accuracy"] <= 1.0

    def test_metadata_has_label_encoder(self, training_type):
        df = _make_df()
        trainer = ModelTrainer(training_type)
        _, metadata, _ = trainer.train(df, INPUTS, TARGETS)
        assert "label_encoder" in metadata
        assert set(metadata["classes"]) == {"No", "Yes"}

    def test_pipeline_used_for_scale_sensitive(self, training_type):
        """Scale-sensitive classifiers must be wrapped in a Pipeline with a StandardScaler step."""
        from sklearn.pipeline import Pipeline
        _SCALE_SENSITIVE = {
            "logistic_regression_classification",
            "svm_classification",
            "knn_classification",
        }
        df = _make_df()
        trainer = ModelTrainer(training_type)
        model, _, _ = trainer.train(df, INPUTS, TARGETS)
        if training_type in _SCALE_SENSITIVE:
            assert isinstance(model, Pipeline), f"{training_type} should be a Pipeline"
            assert "scaler" in model.named_steps, f"{training_type} Pipeline missing 'scaler' step"
        else:
            assert not isinstance(model, Pipeline), f"{training_type} should NOT be a Pipeline"

    def test_confusion_matrix_shape(self, training_type):
        df = _make_df()
        trainer = ModelTrainer(training_type)
        _, _, metrics = trainer.train(df, INPUTS, TARGETS)
        cm = metrics["confusion_matrix"]
        assert len(cm) == 2 and len(cm[0]) == 2


def test_unknown_training_type_raises():
    with pytest.raises(ValueError, match="Unknown training_type"):
        ModelTrainer("this_does_not_exist")


def test_squeeze_y():
    from app.ml.trainer import _squeeze_y
    df = pd.DataFrame({"Churn": ["No", "Yes", "No"]})
    result = _squeeze_y(df)
    assert isinstance(result, pd.Series)
