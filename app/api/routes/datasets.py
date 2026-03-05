"""
POST /datasets/telco-churn/train

Accepts a raw Kaggle Telco CSV upload, runs _preprocess_telco(),
creates a DB record, and dispatches training as a BackgroundTask.
Returns 202 ACCEPTED immediately.
"""
import logging
import traceback
from io import BytesIO

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.training_execution import ModelTrainingExecution
from app.ml.preprocessing import _preprocess_telco, get_dataset_info
from app.ml.trainer import ModelTrainer, TRAINING_FUNCTIONS
from app.ml.storage import save_model
from app.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/datasets", tags=["Datasets"])


# ─── Background task ──────────────────────────────────────────────────────────

async def train_and_store_model(
    training_id: str,
    df: pd.DataFrame,
    inputs: list,
    targets: list,
    training_type: str,
):
    """
    Orchestration entry-point executed in the background.

    Steps:
      1. Mark training as RUNNING in DB
      2. ModelTrainer.train()
      3. evaluate_classification() (inside trainer)
      4. joblib.dump model + metadata → storage (local / S3)
      5. Mark COMPLETED with metrics in DB
      On failure: mark FAILED, store truncated traceback, fire Slack alert.
    """
    from app.database import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        try:
            # Mark RUNNING
            record = await db.get(ModelTrainingExecution, training_id)
            record.status = "RUNNING"
            await db.commit()

            # Train
            trainer = ModelTrainer(training_type=training_type)
            model, metadata, metrics = trainer.train(df, inputs, targets)

            # Save
            save_model(model, metadata, training_id)

            # Mark COMPLETED
            record = await db.get(ModelTrainingExecution, training_id)
            record.status = "COMPLETED"
            record.inputs = inputs
            record.metrics = {
                k: v for k, v in metrics.items()
                if k != "classification_report"  # too verbose for JSON column
            }
            # Store full classification report separately if needed
            record.metrics["classification_report"] = metrics.get("classification_report")
            # Persist the MLflow run ID for traceability
            record.mlflow_run_id = metadata.get("mlflow_run_id")
            await db.commit()

            logger.info(
                "[%s] Training COMPLETED. accuracy=%.4f f1=%.4f",
                training_id,
                metrics["accuracy"],
                metrics["f1"],
            )

        except Exception as exc:
            tb = traceback.format_exc()[-1000:]
            logger.error("[%s] Training FAILED: %s", training_id, tb)

            try:
                record = await db.get(ModelTrainingExecution, training_id)
                record.status = "FAILED"
                record.error_message = tb
                await db.commit()
            except Exception:
                pass

            # Slack alert (fire-and-forget)
            _send_slack_alert(training_id, tb)


def _send_slack_alert(training_id: str, tb: str):
    """Send a Slack webhook notification on training failure."""
    if not settings.slack_webhook_url:
        return
    try:
        import httpx
        httpx.post(
            settings.slack_webhook_url,
            json={
                "text": f":red_circle: Training FAILED | id=`{training_id}`\n```{tb}```"
            },
            timeout=5,
        )
    except Exception as e:
        logger.warning("Slack alert failed: %s", e)


# ─── Route ────────────────────────────────────────────────────────────────────

@router.post("/telco-churn/train", status_code=202)
async def train_telco_churn(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Raw Kaggle Telco CSV file"),
    training_type: str = Form(
        default="random_forest_classification",
        description="Algorithm to use. One of: " + ", ".join(TRAINING_FUNCTIONS.keys()),
    ),
    data_model_id: str = Form(default="telco-churn"),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload the Kaggle Telco CSV and trigger async model training.

    Returns 202 ACCEPTED immediately. Poll GET /train/{training_id}/status
    to check progress and retrieve metrics once complete.
    """
    if training_type not in TRAINING_FUNCTIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported training_type '{training_type}'. Choose from: {list(TRAINING_FUNCTIONS.keys())}",
        )

    # Parse CSV
    try:
        content = await file.read()
        df_raw = pd.read_csv(BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {e}")

    # Preprocess
    try:
        df, inputs, targets = _preprocess_telco(df_raw)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    dataset_info = get_dataset_info(df)
    logger.info(
        "[run] Telco dataset loaded: %d rows, inputs=%s, target=%s, training_type=%s",
        dataset_info["rows"], inputs, targets, training_type,
    )

    # Create DB record
    record = ModelTrainingExecution(
        data_model_id=data_model_id,
        training_type=training_type,
        status="PENDING",
        inputs=inputs,
        targets=targets,
        dataset_info=dataset_info,
    )
    db.add(record)
    await db.commit()
    await db.refresh(record)
    training_id = record.id

    # Enqueue background training
    background_tasks.add_task(
        train_and_store_model,
        training_id=training_id,
        df=df,
        inputs=inputs,
        targets=targets,
        training_type=training_type,
    )

    return {
        "training_id": training_id,
        "status": "PENDING",
        "message": "Training enqueued. Poll GET /train/{training_id}/status for progress.",
        "dataset_info": dataset_info,
    }
