from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field


SUPPORTED_TRAINING_TYPES = [
    "random_forest_classification",
    "gradient_boosting_classification",
    "logistic_regression_classification",
    "svm_classification",
    "decision_tree_classification",
    "knn_classification",
]


class TrainingStatusResponse(BaseModel):
    id: str
    data_model_id: str
    training_type: str
    status: str
    inputs: Optional[list] = None
    targets: Optional[list] = None
    metrics: Optional[dict] = None
    error_message: Optional[str] = None
    dataset_info: Optional[dict] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
