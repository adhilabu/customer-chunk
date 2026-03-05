"""
POST /predict — run inference on a trained model.
"""
import logging

from fastapi import APIRouter, HTTPException

from app.ml.predictor import run_prediction
from app.schemas.prediction import PredictRequest, PredictResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Run churn prediction using a trained model.

    Two input modes:
     - **features_override**: Direct feature dict (fastest).
     - **user_query**: Natural language, parsed by GPT-4o to extract features.

    Both can be combined; features_override takes priority.
    Every prediction is logged to enable drift monitoring via GET /monitoring/drift/{training_id}.
    """
    if not request.features_override and not request.user_query:
        raise HTTPException(
            status_code=422,
            detail="Provide at least one of: features_override or user_query.",
        )

    try:
        result = await run_prediction(
            training_id=request.training_id,
            features_override=request.features_override,
            user_query=request.user_query,
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error("Prediction failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
