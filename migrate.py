"""
migrate.py — lightweight database migration script.

Run this once whenever new columns or tables are added to the SQLAlchemy
models but the existing churn.db was created before those changes.

Usage:
    source venv/bin/activate
    python migrate.py

This is safe to run multiple times (all operations are idempotent).
"""
import sqlite3
import pathlib
import sys

DB_PATH = pathlib.Path("churn.db")


def get_columns(cur: sqlite3.Cursor, table: str) -> set:
    return {row[1] for row in cur.execute(f"PRAGMA table_info({table})")}


def get_tables(cur: sqlite3.Cursor) -> set:
    return {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def migrate(con: sqlite3.Connection) -> None:
    cur = con.cursor()
    tables = get_tables(cur)

    # ── model_training_executions ─────────────────────────────────────────────
    if "model_training_executions" in tables:
        cols = get_columns(cur, "model_training_executions")

        if "mlflow_run_id" not in cols:
            cur.execute(
                "ALTER TABLE model_training_executions ADD COLUMN mlflow_run_id VARCHAR(64)"
            )
            print("✅ Added  model_training_executions.mlflow_run_id")
        else:
            print("ℹ️  model_training_executions.mlflow_run_id already exists")
    else:
        print("⚠️  model_training_executions table not found — will be created by app startup")

    # ── prediction_logs ───────────────────────────────────────────────────────
    if "prediction_logs" not in tables:
        cur.execute("""
            CREATE TABLE prediction_logs (
                id               VARCHAR(36)  PRIMARY KEY,
                training_id      VARCHAR(36)  NOT NULL,
                features         TEXT,
                prediction       VARCHAR(10)  NOT NULL,
                prediction_label REAL,
                confidence       REAL,
                probabilities    TEXT,
                created_at       DATETIME     DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cur.execute(
            "CREATE INDEX ix_prediction_logs_training_id "
            "ON prediction_logs (training_id)"
        )
        print("✅ Created  prediction_logs table + index")
    else:
        print("ℹ️  prediction_logs table already exists")

    con.commit()


def main() -> None:
    if not DB_PATH.exists():
        print(f"ℹ️  {DB_PATH} not found — the app will create it fresh on first startup.")
        sys.exit(0)

    print(f"Migrating {DB_PATH.resolve()} ...")
    con = sqlite3.connect(DB_PATH)
    try:
        migrate(con)
    finally:
        con.close()
    print("Migration complete.")


if __name__ == "__main__":
    main()
