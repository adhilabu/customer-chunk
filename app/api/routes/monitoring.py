"""
Monitoring endpoints — drift detection and prediction log inspection.

Routes:
  GET /monitoring/drift/{training_id}         → PSI drift report
  GET /monitoring/predictions/{training_id}   → Paginated prediction log
  GET /monitoring/summary                     → Aggregate stats across all models
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select, func as sql_func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.prediction_log import PredictionLog
from app.models.training_execution import ModelTrainingExecution
from app.ml.storage import load_model
from app.ml.drift import compute_feature_drift
from app.schemas.monitoring import (
    DriftReport,
    PredictionLogsResponse,
    PredictionLogEntry,
    MonitoringSummary,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/monitoring", tags=["Monitoring"])


# ─── GET /monitoring/drift/{training_id} ─────────────────────────────────────

@router.get("/drift/{training_id}", response_model=DriftReport)
async def get_drift_report(
    training_id: str,
    last_n: int = Query(
        default=500,
        ge=1,
        le=5000,
        description="Number of most recent predictions to analyse",
    ),
    db: AsyncSession = Depends(get_db),
):
    """
    Compute PSI drift between the training distribution and recent predictions.

    PSI interpretation:
    - **< 0.10** → Stable — no action needed
    - **0.10–0.25** → Warning — monitor closely
    - **≥ 0.25** → Critical — consider retraining

    Returns per-feature PSI scores and an overall alert level.
    """
    # 1. Verify training record exists
    training = await db.get(ModelTrainingExecution, training_id)
    if not training:
        raise HTTPException(status_code=404, detail=f"Training run '{training_id}' not found.")
    if training.status != "COMPLETED":
        raise HTTPException(
            status_code=409,
            detail=f"Training is in status '{training.status}', not COMPLETED. Drift unavailable.",
        )

    # 2. Load model metadata to get reference_stats
    try:
        _, metadata = load_model(training_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    reference_stats = metadata.get("reference_stats")
    if not reference_stats:
        raise HTTPException(
            status_code=422,
            detail=(
                "No reference distribution found in model metadata. "
                "Please retrain the model with the updated pipeline to enable drift monitoring."
            ),
        )

    # 3. Fetch recent prediction logs
    stmt = (
        select(PredictionLog)
        .where(PredictionLog.training_id == training_id)
        .order_by(PredictionLog.created_at.desc())
        .limit(last_n)
    )
    result = await db.execute(stmt)
    logs = result.scalars().all()
    recent_features = [log.features for log in logs if log.features]

    # 4. Compute drift
    drift_result = compute_feature_drift(reference_stats, recent_features)

    return DriftReport(training_id=training_id, **drift_result)


# ─── GET /monitoring/predictions/{training_id} ───────────────────────────────

@router.get("/predictions/{training_id}", response_model=PredictionLogsResponse)
async def get_prediction_logs(
    training_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """
    Retrieve paginated prediction logs for a specific training run.
    Most recent predictions appear first.
    """
    training = await db.get(ModelTrainingExecution, training_id)
    if not training:
        raise HTTPException(status_code=404, detail=f"Training run '{training_id}' not found.")

    offset = (page - 1) * page_size

    # Total count
    count_stmt = (
        select(sql_func.count())
        .select_from(PredictionLog)
        .where(PredictionLog.training_id == training_id)
    )
    total = (await db.execute(count_stmt)).scalar_one()

    # Paginated items
    items_stmt = (
        select(PredictionLog)
        .where(PredictionLog.training_id == training_id)
        .order_by(PredictionLog.created_at.desc())
        .offset(offset)
        .limit(page_size)
    )
    rows = (await db.execute(items_stmt)).scalars().all()

    return PredictionLogsResponse(
        training_id=training_id,
        total=total,
        page=page,
        page_size=page_size,
        items=[PredictionLogEntry(**row.to_dict()) for row in rows],
    )


# ─── GET /monitoring/summary ──────────────────────────────────────────────────

@router.get("/summary", response_model=MonitoringSummary)
async def get_monitoring_summary(db: AsyncSession = Depends(get_db)):
    """
    Aggregate monitoring statistics across all models.
    Shows total predictions made and churn rate per model.
    """
    # Total predictions
    total_stmt = select(sql_func.count()).select_from(PredictionLog)
    total_predictions = (await db.execute(total_stmt)).scalar_one()

    # Predictions grouped by training_id
    by_model_stmt = (
        select(PredictionLog.training_id, sql_func.count().label("cnt"))
        .group_by(PredictionLog.training_id)
    )
    by_model_rows = (await db.execute(by_model_stmt)).all()
    predictions_by_model = {row.training_id: row.cnt for row in by_model_rows}

    # Churn rate per training_id (prediction == "Yes")
    churn_rate_by_model: dict = {}
    for tid, count in predictions_by_model.items():
        churn_stmt = (
            select(sql_func.count())
            .select_from(PredictionLog)
            .where(
                PredictionLog.training_id == tid,
                PredictionLog.prediction == "Yes",
            )
        )
        churn_count = (await db.execute(churn_stmt)).scalar_one()
        churn_rate_by_model[tid] = round(churn_count / count * 100, 2) if count > 0 else 0.0

    return MonitoringSummary(
        total_predictions=total_predictions,
        predictions_by_model=predictions_by_model,
        churn_rate_by_model=churn_rate_by_model,
    )
