"""
Drift detection using Population Stability Index (PSI).

PSI measures how much a feature's distribution has shifted
between a reference period (training data) and recent predictions.

Interpretation:
  PSI < 0.10  → Stable        (no significant shift)
  PSI < 0.25  → Some shift    (monitor closely)
  PSI ≥ 0.25  → Significant drift (consider retraining)

Reference: Yurdakul (2018) — "Statistical Properties of PSI"
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ─── PSI thresholds ──────────────────────────────────────────────────────────
PSI_STABLE = 0.10
PSI_WARNING = 0.25


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Compute PSI between an expected (reference) distribution and an actual distribution.

    Args:
        expected: 1-D array of reference values (from training data)
        actual:   1-D array of recent values (from prediction logs)
        bins:     Number of histogram bins (default 10)

    Returns:
        PSI value (float ≥ 0). Returns 0.0 if actual is empty.
    """
    if len(actual) == 0:
        return 0.0

    # Use the range from combined data to build consistent bins
    min_val = min(expected.min(), actual.min())
    max_val = max(expected.max(), actual.max())

    # Avoid division edge case when all values are identical
    if min_val == max_val:
        return 0.0

    breakpoints = np.linspace(min_val, max_val, bins + 1)

    def _bucket_percents(arr: np.ndarray) -> np.ndarray:
        counts, _ = np.histogram(arr, bins=breakpoints)
        # Replace zero counts with a small epsilon to avoid log(0)
        pcts = np.where(counts == 0, 1e-6, counts / len(arr))
        return pcts

    expected_pcts = _bucket_percents(expected)
    actual_pcts = _bucket_percents(actual)

    psi_value = float(np.sum(
        (actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts)
    ))
    return psi_value


def drift_alert_level(psi: float) -> str:
    """Return a human-readable alert level based on PSI value."""
    if psi < PSI_STABLE:
        return "stable"
    if psi < PSI_WARNING:
        return "warning"
    return "critical"


def compute_feature_drift(
    reference_stats: Dict[str, Any],
    recent_features: List[Dict[str, float]],
) -> Dict[str, Any]:
    """
    Compute per-feature PSI drift between training reference stats and recent predictions.

    Args:
        reference_stats:  Dict from model metadata["reference_stats"].
                          Keys are feature names; values have "histogram" sub-dict
                          with "counts" and "bin_edges".
        recent_features:  List of feature dicts from PredictionLog rows.
                          Each dict maps feature_name → numeric value.

    Returns:
        {
            "n_predictions": int,
            "psi_per_feature": {feature_name: float, ...},
            "alert_per_feature": {feature_name: "stable"|"warning"|"critical"},
            "max_psi": float,
            "overall_alert": "stable"|"warning"|"critical",
            "features_analyzed": int,
        }
    """
    if not recent_features:
        return {
            "n_predictions": 0,
            "psi_per_feature": {},
            "alert_per_feature": {},
            "max_psi": 0.0,
            "overall_alert": "stable",
            "features_analyzed": 0,
            "message": "No predictions logged yet — drift cannot be computed.",
        }

    psi_per_feature: Dict[str, float] = {}
    alert_per_feature: Dict[str, str] = {}

    for feature_name, ref_info in reference_stats.items():
        # Reconstruct reference distribution from histogram
        hist = ref_info.get("histogram", {})
        counts = np.array(hist.get("counts", []), dtype=float)
        bin_edges = np.array(hist.get("bin_edges", []), dtype=float)

        if len(counts) == 0 or len(bin_edges) < 2:
            logger.debug("Skipping feature '%s' — no histogram data", feature_name)
            continue

        # Reconstruct expected sample by bin midpoints (approx reference distribution)
        bin_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
        expected = np.repeat(bin_midpoints, counts.astype(int))
        if len(expected) == 0:
            continue

        # Collect actual values from recent predictions
        actual_vals = [
            float(row[feature_name])
            for row in recent_features
            if feature_name in row and row[feature_name] is not None
        ]
        if not actual_vals:
            continue
        actual = np.array(actual_vals)

        psi = compute_psi(expected, actual)
        psi_per_feature[feature_name] = round(psi, 5)
        alert_per_feature[feature_name] = drift_alert_level(psi)

    max_psi = max(psi_per_feature.values(), default=0.0)
    overall_alert = drift_alert_level(max_psi)

    return {
        "n_predictions": len(recent_features),
        "psi_per_feature": psi_per_feature,
        "alert_per_feature": alert_per_feature,
        "max_psi": round(max_psi, 5),
        "overall_alert": overall_alert,
        "features_analyzed": len(psi_per_feature),
    }
