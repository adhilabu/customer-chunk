"""
Predictor — loads a trained model and runs inference.

Two input modes:
  1. features_override: Dict of direct feature values (API clients, dashboards)
  2. user_query: Natural language string parsed by GPT-4o to extract feature values

Every prediction is asynchronously logged to the prediction_logs table for
drift monitoring via GET /monitoring/drift/{training_id}.
"""
import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from app.ml.storage import load_model

logger = logging.getLogger(__name__)


# ─── LLM feature extraction ───────────────────────────────────────────────────

def _parse_features_from_query(user_query: str, feature_names: list) -> Dict[str, Any]:
    """
    Use GPT-4o to extract feature values from a natural-language query.
    Falls back gracefully if OPENAI_API_KEY is not set.
    """
    from app.config import settings

    if not settings.openai_api_key:
        logger.warning("OPENAI_API_KEY not set — skipping LLM feature parsing")
        return {}

    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)

        system_prompt = (
            "You are a data extraction assistant. Given a natural language description "
            "of a telecom customer, extract the numeric feature values and return them as "
            "a JSON object. Only include features from this list: "
            + str(feature_names)
            + ". If a feature is not mentioned, omit it. Return only valid JSON."
        )

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )

        import json
        parsed = json.loads(response.choices[0].message.content)
        logger.info("GPT-4o extracted features: %s", parsed)
        return parsed
    except Exception as e:
        logger.error("LLM feature parsing failed: %s", e)
        return {}


# ─── Prediction logging ────────────────────────────────────────────────────────

async def _log_prediction(
    training_id: str,
    features: Dict[str, float],
    result: Dict[str, Any],
) -> None:
    """
    Asynchronously write a PredictionLog row to the database.
    Failures are silently swallowed so they never break inference.
    """
    try:
        from app.database import AsyncSessionLocal
        from app.models.prediction_log import PredictionLog

        async with AsyncSessionLocal() as db:
            log_entry = PredictionLog(
                training_id=training_id,
                features=features,
                prediction=result["prediction"],
                prediction_label=float(result["prediction_label"]),
                confidence=result.get("confidence"),
                probabilities=result.get("probabilities"),
            )
            db.add(log_entry)
            await db.commit()
    except Exception as exc:
        logger.warning("PredictionLog write failed (non-fatal): %s", exc)


# ─── Main inference function ───────────────────────────────────────────────────

async def run_prediction(
    training_id: str,
    features_override: Optional[Dict[str, Any]] = None,
    user_query: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load the trained model and run inference.

    Priority: features_override > parsed from user_query.

    Logs every prediction to the DB for drift monitoring.
    Returns a dict matching PredictResponse schema.
    """
    # 1. Load model + metadata from storage
    model, metadata = load_model(training_id)

    stored_inputs: list = metadata["inputs"]
    label_encoder = metadata["label_encoder"]
    # Note: scaler is now baked into the Pipeline for scale-sensitive models.
    # model.predict() / model.predict_proba() handle scaling transparently.

    # 2. Resolve feature values
    parsed_from_query = False
    features: Dict[str, Any] = {}

    if user_query:
        features = _parse_features_from_query(user_query, stored_inputs)
        parsed_from_query = bool(features)

    if features_override:
        features.update(features_override)  # override takes priority

    if not features:
        raise ValueError(
            "No features provided. Pass features_override or user_query."
        )

    # 3. Build feature DataFrame with the exact columns used during training
    row: Dict[str, float] = {}
    for col in stored_inputs:
        row[col] = float(features.get(col, 0.0))

    X = pd.DataFrame([row])[stored_inputs]
    logger.info("Inference input: %s", row)

    # 4. Predict — Pipeline applies scaling internally for scale-sensitive models
    pred_encoded = model.predict(X)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]  # "Yes" or "No"

    # 5. Confidence / probabilities
    confidence: Optional[float] = None
    probabilities: Optional[Dict[str, float]] = None
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = label_encoder.classes_.tolist()
        probabilities = {cls: float(p) for cls, p in zip(classes, probs)}
        confidence = float(probs[pred_encoded])

    result = {
        "training_id": training_id,
        "prediction": str(pred_label),
        "prediction_label": int(pred_encoded),
        "confidence": confidence,
        "probabilities": probabilities,
        "features_used": row,
        "parsed_from_query": parsed_from_query,
    }

    # 7. Log prediction asynchronously (non-blocking, failure-tolerant)
    await _log_prediction(training_id, row, result)

    return result
