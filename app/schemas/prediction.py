from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    training_id: str = Field(..., description="ID of the completed training run")
    user_email: Optional[str] = Field(default=None, description="Optional requestor email")
    user_query: Optional[str] = Field(
        default=None,
        description="Natural language query to be parsed by GPT-4o for feature extraction",
    )
    features_override: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Direct feature values that override or supplement model defaults",
    )


class PredictResponse(BaseModel):
    training_id: str
    prediction: str                  # "Yes" or "No"
    prediction_label: int            # 1 or 0
    confidence: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    features_used: Optional[Dict[str, Any]] = None
    parsed_from_query: bool = False
