from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from typing import List
import os


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="sqlite+aiosqlite:///./churn.db",
        description="Database connection URL",
    )

    # Model Storage
    model_storage_path: str = Field(default="./models", description="Local model storage directory")
    use_s3: bool = Field(default=False)
    aws_access_key_id: str = Field(default="")
    aws_secret_access_key: str = Field(default="")
    aws_region: str = Field(default="us-east-1")
    s3_bucket_name: str = Field(default="")
    s3_endpoint_url: str = Field(default="")

    # OpenAI
    openai_api_key: str = Field(default="")

    # App
    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")
    cors_origins: List[str] = Field(
        default=["http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:5500"]
    )

    # MLflow
    mlflow_tracking_uri: str = Field(default="./mlruns", description="MLflow tracking server URI")
    mlflow_experiment_name: str = Field(default="telco-churn", description="MLflow experiment name")
    mlflow_f1_quality_gate: float = Field(default=0.60, description="Min F1 to promote model to Production")

    # Notifications
    slack_webhook_url: str = Field(default="")

    def ensure_dirs(self):
        os.makedirs(self.model_storage_path, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
