"""
GET /models — list all model training runs.
"""
from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.training_execution import ModelTrainingExecution
from app.schemas.training import TrainingStatusResponse

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("", response_model=list[TrainingStatusResponse])
async def list_models(
    limit: int = 50,
    status: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    """
    List all training runs.

    Optional `status` filter: PENDING | RUNNING | COMPLETED | FAILED
    """
    query = select(ModelTrainingExecution).order_by(desc(ModelTrainingExecution.created_at)).limit(limit)
    if status:
        query = query.where(ModelTrainingExecution.status == status.upper())
    result = await db.execute(query)
    return [r.to_dict() for r in result.scalars().all()]
