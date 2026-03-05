"""pytest configuration — uses an in-memory SQLite database for all tests."""
import os
import pytest

# Override database URL to in-memory SQLite before any app imports
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("MODEL_STORAGE_PATH", "/tmp/churn_test_models")
os.environ.setdefault("USE_S3", "false")
