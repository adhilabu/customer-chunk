"""
Monitoring schemas — request/response models for drift and prediction log endpoints.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FeatureDriftDetail(BaseModel):
    psi: float = Field(..., description="Population Stability Index for this feature")
    alert: str = Field(..., description="stable | warning | critical")


class DriftReport(BaseModel):
    training_id: str
    n_predictions: int = Field(..., description="Number of predictions analysed")
    features_analyzed: int
    psi_per_feature: Dict[str, float] = Field(
        ..., description="PSI score per feature (lower = more stable)"
    )
    alert_per_feature: Dict[str, str] = Field(
        ..., description="Alert level per feature: stable | warning | critical"
    )
    max_psi: float = Field(..., description="Highest PSI across all features")
    overall_alert: str = Field(
        ..., description="Overall drift alert: stable | warning | critical"
    )
    message: Optional[str] = None


class PredictionLogEntry(BaseModel):
    id: str
    training_id: str
    features: Dict[str, Any]
    prediction: str
    prediction_label: Optional[float]
    confidence: Optional[float]
    probabilities: Optional[Dict[str, float]]
    created_at: Optional[str]


class PredictionLogsResponse(BaseModel):
    training_id: str
    total: int
    page: int
    page_size: int
    items: List[PredictionLogEntry]


class MonitoringSummary(BaseModel):
    total_predictions: int
    predictions_by_model: Dict[str, int]
    churn_rate_by_model: Dict[str, float]
