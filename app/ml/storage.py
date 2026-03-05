"""
Model storage — saves/loads model and metadata.

Default: local filesystem (./models/).
Optional: S3 / DigitalOcean Spaces (when USE_S3=true and credentials present).
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib

from app.config import settings

logger = logging.getLogger(__name__)


# ─── Local helpers ────────────────────────────────────────────────────────────

def _local_model_dir(training_id: str) -> Path:
    d = Path(settings.model_storage_path) / training_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _local_save(obj: Any, path: Path) -> None:
    joblib.dump(obj, path, compress=3)
    logger.info("Saved to local path: %s", path)


def _local_load(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


# ─── S3 helpers ───────────────────────────────────────────────────────────────

def _s3_client():
    import boto3
    kwargs: dict = dict(
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_region,
    )
    if settings.s3_endpoint_url:
        kwargs["endpoint_url"] = settings.s3_endpoint_url
    return boto3.client("s3", **kwargs)


def _s3_key(training_id: str, filename: str) -> str:
    return f"{training_id}/{filename}"


# ─── Public API ───────────────────────────────────────────────────────────────

def save_model(model: Any, metadata: Dict[str, Any], training_id: str) -> None:
    """
    Persist model.pkl and model_metadata.pkl for a given training run.

    Saves to local disk. If USE_S3=true, also uploads to S3/Spaces.
    """
    local_dir = _local_model_dir(training_id)
    model_path = local_dir / "model.pkl"
    meta_path = local_dir / "model_metadata.pkl"

    _local_save(model, model_path)
    _local_save(metadata, meta_path)

    if settings.use_s3 and settings.s3_bucket_name:
        try:
            client = _s3_client()
            client.upload_file(str(model_path), settings.s3_bucket_name, _s3_key(training_id, "model.pkl"))
            client.upload_file(str(meta_path), settings.s3_bucket_name, _s3_key(training_id, "model_metadata.pkl"))
            logger.info("Uploaded model to S3 bucket: %s/%s/", settings.s3_bucket_name, training_id)
        except Exception as e:
            logger.warning("S3 upload failed (local copy still available): %s", e)


def load_model(training_id: str) -> Tuple[Any, Dict[str, Any]]:
    """
    Load model and metadata for a given training run.

    Tries local cache first; downloads from S3 if not present locally.
    Returns (model, metadata)
    """
    local_dir = _local_model_dir(training_id)
    model_path = local_dir / "model.pkl"
    meta_path = local_dir / "model_metadata.pkl"

    # Download from S3 if not cached locally
    if not model_path.exists() and settings.use_s3 and settings.s3_bucket_name:
        try:
            client = _s3_client()
            client.download_file(settings.s3_bucket_name, _s3_key(training_id, "model.pkl"), str(model_path))
            client.download_file(settings.s3_bucket_name, _s3_key(training_id, "model_metadata.pkl"), str(meta_path))
            logger.info("Downloaded model from S3 for training_id=%s", training_id)
        except Exception as e:
            raise FileNotFoundError(
                f"Model not found locally or on S3 for training_id={training_id}: {e}"
            ) from e

    model = _local_load(model_path)
    metadata = _local_load(meta_path)
    logger.info("Loaded model for training_id=%s", training_id)
    return model, metadata
