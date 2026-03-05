"""
FastAPI application entrypoint.

Registers all routers, sets up lifespan (DB init),
and configures CORS for the frontend dashboard.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from app.config import settings
from app.database import init_db
from app.api.routes import datasets, training, prediction, models, monitoring

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: create DB tables. Shutdown: (nothing extra needed)."""
    logger.info("🚀 Starting Telco Churn API — environment=%s", settings.app_env)
    await init_db()
    logger.info("✅ Database initialised")
    yield
    logger.info("🛑 Shutting down")


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description=(
        "**Algos.ai AI SaaS** — end-to-end churn prediction platform.\n\n"
        "Upload a Kaggle Telco CSV → async training → REST inference.\n\n"
        "6 scikit-learn classifiers, LLM-powered natural language inference, "
        "S3/local model storage."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────

app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(prediction.router)
app.include_router(models.router)
app.include_router(monitoring.router)


# ─── Health & root ────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/", tags=["System"], include_in_schema=False)
async def root():
    """Serve the frontend dashboard if present."""
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {
        "message": "Telco Customer Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }
