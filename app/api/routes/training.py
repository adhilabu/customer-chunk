"""
GET  /train/{training_id}/status  — poll status of a training run
GET  /train                       — list recent training runs
"""
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.training_execution import ModelTrainingExecution
from app.schemas.training import TrainingStatusResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/train", tags=["Training"])


@router.get("/{training_id}/status", response_model=TrainingStatusResponse)
async def get_training_status(
    training_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Poll the status and metrics for a specific training run."""
    record = await db.get(ModelTrainingExecution, training_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Training run '{training_id}' not found.")
    return record.to_dict()


@router.get("/", response_model=list[TrainingStatusResponse])
async def list_training_runs(
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    """List recent training runs, newest first."""
    result = await db.execute(
        select(ModelTrainingExecution)
        .order_by(desc(ModelTrainingExecution.created_at))
        .limit(limit)
    )
    records = result.scalars().all()
    return [r.to_dict() for r in records]
