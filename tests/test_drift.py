"""
Unit tests for the PSI-based drift detection module.

Tests verify:
  - PSI = 0 for identical distributions
  - PSI > 0.25 (critical) for heavily shifted distributions
  - PSI between stable/warning/critical thresholds maps to correct alert string
  - compute_feature_drift() handles empty predictions gracefully
  - compute_feature_drift() returns correct keys and per-feature scores
"""
import numpy as np
import pytest

from app.ml.drift import (
    compute_psi,
    compute_feature_drift,
    drift_alert_level,
    PSI_STABLE,
    PSI_WARNING,
)


# ─── compute_psi ─────────────────────────────────────────────────────────────

class TestComputePSI:
    def test_identical_distributions_psi_is_zero(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
        psi = compute_psi(arr, arr)
        assert psi == pytest.approx(0.0, abs=1e-3)

    def test_no_drift_similar_distributions(self):
        rng = np.random.default_rng(0)
        expected = rng.normal(loc=50.0, scale=10.0, size=1000)
        actual = rng.normal(loc=50.0, scale=10.0, size=500)
        psi = compute_psi(expected, actual)
        assert psi < PSI_STABLE, f"Expected PSI < {PSI_STABLE}, got {psi}"

    def test_significant_drift_high_psi(self):
        rng = np.random.default_rng(1)
        expected = rng.normal(loc=10.0, scale=1.0, size=1000)
        actual = rng.normal(loc=90.0, scale=1.0, size=500)  # completely different range
        psi = compute_psi(expected, actual)
        assert psi >= PSI_WARNING, f"Expected PSI >= {PSI_WARNING} (critical drift), got {psi}"

    def test_empty_actual_returns_zero(self):
        expected = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        psi = compute_psi(expected, np.array([]))
        assert psi == 0.0

    def test_all_same_values_returns_zero(self):
        arr = np.array([5.0] * 100)
        psi = compute_psi(arr, arr)
        assert psi == 0.0


# ─── drift_alert_level ────────────────────────────────────────────────────────

class TestDriftAlertLevel:
    def test_stable(self):
        assert drift_alert_level(0.05) == "stable"

    def test_boundary_stable(self):
        assert drift_alert_level(0.099) == "stable"

    def test_warning(self):
        assert drift_alert_level(0.15) == "warning"

    def test_critical(self):
        assert drift_alert_level(0.30) == "critical"

    def test_boundary_warning_critical(self):
        assert drift_alert_level(PSI_WARNING) == "critical"


# ─── compute_feature_drift ────────────────────────────────────────────────────

def _make_reference_stats(feature_name: str, lo: float = 0.0, hi: float = 100.0):
    """Build a synthetic reference_stats dict for one feature."""
    arr = np.linspace(lo, hi, 200)
    counts, bin_edges = np.histogram(arr, bins=10)
    return {
        feature_name: {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "histogram": {
                "counts": counts.tolist(),
                "bin_edges": bin_edges.tolist(),
            },
        }
    }


class TestComputeFeatureDrift:
    def test_no_predictions_returns_stable(self):
        ref = _make_reference_stats("tenure")
        result = compute_feature_drift(ref, [])
        assert result["overall_alert"] == "stable"
        assert result["n_predictions"] == 0
        assert "message" in result

    def test_stable_prediction_distribution(self):
        ref = _make_reference_stats("tenure", lo=0.0, hi=72.0)
        # Predictions drawn from the same range
        recent = [{"tenure": float(v)} for v in np.linspace(0.0, 72.0, 100)]
        result = compute_feature_drift(ref, recent)
        assert result["features_analyzed"] == 1
        assert "tenure" in result["psi_per_feature"]
        assert "tenure" in result["alert_per_feature"]
        assert result["overall_alert"] in ("stable", "warning", "critical")

    def test_critical_drift_detected(self):
        ref = _make_reference_stats("MonthlyCharges", lo=20.0, hi=60.0)
        # Predictions in a totally different range
        recent = [{"MonthlyCharges": float(v)} for v in np.linspace(80.0, 120.0, 200)]
        result = compute_feature_drift(ref, recent)
        assert result["psi_per_feature"]["MonthlyCharges"] >= PSI_WARNING
        assert result["alert_per_feature"]["MonthlyCharges"] == "critical"
        assert result["overall_alert"] == "critical"

    def test_multiple_features(self):
        ref = {}
        ref.update(_make_reference_stats("tenure", 0, 72))
        ref.update(_make_reference_stats("MonthlyCharges", 20, 120))
        recent = [
            {"tenure": float(t), "MonthlyCharges": float(m)}
            for t, m in zip(
                np.linspace(0, 72, 100),
                np.linspace(20, 120, 100),
            )
        ]
        result = compute_feature_drift(ref, recent)
        assert result["features_analyzed"] == 2
        assert "tenure" in result["psi_per_feature"]
        assert "MonthlyCharges" in result["psi_per_feature"]
        assert result["max_psi"] == max(result["psi_per_feature"].values())

    def test_missing_feature_in_predictions_skipped(self):
        ref = _make_reference_stats("tenure")
        # Predictions don't include 'tenure'
        recent = [{"MonthlyCharges": 50.0}] * 10
        result = compute_feature_drift(ref, recent)
        # Should still run without error; tenure has no recent data → skipped
        assert result["features_analyzed"] == 0
        assert result["overall_alert"] == "stable"
