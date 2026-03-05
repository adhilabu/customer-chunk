# Telco Customer Churn — MLOps Platform
### FastAPI · scikit-learn · MLflow · PSI Drift Monitoring

> End-to-end MLOps pipeline: CSV upload → async ML training → MLflow tracking → REST inference → drift monitoring

---

## Architecture

```
POST /datasets/telco-churn/train
         │
         ▼
  _preprocess_telco()       ← drop customerID, OHE categoricals, coerce TotalCharges
         │
         ▼
  ModelTrainingExecution    ← DB record (PENDING → RUNNING → COMPLETED)
         │
         ▼
  BackgroundTask            ← HTTP returns 202 immediately
         │
         ▼
  train_and_store_model()
     │
     ├── ModelTrainer.train()        ← TRAINING_FUNCTIONS dict (6 algorithms)
     ├── mlflow.start_run()          ← logs params, metrics, model artifact
     ├── MLflow Model Registry       ← registers model; F1 ≥ 0.60 → Production
     ├── evaluate_classification()
     ├── joblib.dump → model.pkl + model_metadata.pkl  (reference_stats stored)
     └── local / S3 storage

POST /predict
     └── run_prediction()  →  PredictionLog saved to DB  →  drift detection feed

GET /monitoring/drift/{id}  →  PSI per feature vs training distribution
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Defaults work out of the box (SQLite + local MLflow + local model storage)
```

### 3. Start the API

```bash
uvicorn app.main:app --reload --port 8080
```

Swagger UI → **http://localhost:8080/docs**

### 4. Open the Frontend Dashboard

```bash
cd frontend && python -m http.server 3001
```

Dashboard → **http://localhost:3001**

### 5. Launch MLflow UI

```bash
source venv/bin/activate
mlflow ui --port 5001
```

MLflow → **http://localhost:5001** — view experiments, metrics, and the Model Registry.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/datasets/telco-churn/train` | `POST` multipart | Upload CSV → trigger async training |
| `/train/{id}/status` | `GET` | Poll training status + metrics |
| `/predict` | `POST` | Run inference (features dict or natural language) |
| `/models` | `GET` | List all training runs |
| `/monitoring/drift/{id}` | `GET` | PSI drift report vs training distribution |
| `/monitoring/predictions/{id}` | `GET` | Paginated prediction log |
| `/monitoring/summary` | `GET` | Aggregate churn rates across all models |
| `/health` | `GET` | Health check |
| `/docs` | `GET` | Swagger UI |

### Train

```bash
curl -X POST http://localhost:8080/datasets/telco-churn/train \
  -F "file=@WA_Fn-UseC_-Telco-Customer-Churn.csv" \
  -F "training_type=gradient_boosting_classification"
```

Response `202`:
```json
{
  "training_id": "abc-123-...",
  "status": "PENDING",
  "message": "Training enqueued. Poll GET /train/{training_id}/status for progress.",
  "dataset_info": { "rows": 7043, "churn_rate_pct": 26.54 }
}
```

### Predict

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "training_id": "abc-123-...",
    "features_override": {
      "tenure": 6,
      "MonthlyCharges": 80.0,
      "TotalCharges": 480.0,
      "SeniorCitizen": 0
    }
  }'
```

Or with natural language (requires `OPENAI_API_KEY`):
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"training_id": "abc-123-...", "user_query": "Senior customer, 6 months tenure, pays 80 per month"}'
```

### Drift Report

```bash
curl "http://localhost:8080/monitoring/drift/abc-123-...?last_n=500"
```

```json
{
  "training_id": "abc-123-...",
  "n_predictions": 47,
  "overall_alert": "stable",
  "max_psi": 0.043,
  "psi_per_feature": {
    "tenure": 0.021,
    "MonthlyCharges": 0.043,
    "TotalCharges": 0.008
  },
  "alert_per_feature": {
    "tenure": "stable",
    "MonthlyCharges": "stable",
    "TotalCharges": "stable"
  }
}
```

**PSI interpretation:**

| PSI | Alert | Action |
|---|---|---|
| < 0.10 | 🟢 stable | No action needed |
| 0.10–0.25 | 🟡 warning | Monitor closely |
| ≥ 0.25 | 🔴 critical | Consider retraining |

---

## Supported Algorithms

| `training_type` | Algorithm | Notes |
|---|---|---|
| `random_forest_classification` | Random Forest (100 trees) | Good baseline |
| `gradient_boosting_classification` | Gradient Boosting | ⭐ Best F1 |
| `logistic_regression_classification` | Logistic Regression | Fast, interpretable |
| `svm_classification` | SVM (RBF kernel) | Auto-scaled |
| `decision_tree_classification` | Decision Tree | Most interpretable |
| `knn_classification` | KNN (k=5) | Auto-scaled |

Adding a new algorithm = **one line** in `TRAINING_FUNCTIONS` dict.

---

## MLflow Model Registry

Every training run:
1. Logs hyperparameters, metrics, and the sklearn model artifact
2. Registers the model as `churn-{training_type}` in the MLflow registry
3. Auto-promotes to **Production** stage if F1 ≥ 0.60 (configurable via `MLFLOW_F1_QUALITY_GATE`)

```
mlruns/              ← local tracking store (committed as empty dir, data gitignored)
├── 0/               ← default experiment
└── <experiment>/    ← telco-churn experiment
    └── <run_id>/    ← one folder per training run
```

---

## Dataset

[Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
`WA_Fn-UseC_-Telco-Customer-Churn.csv` — 7,043 rows, 21 columns, ~27% churn rate

**Preprocessing steps:** drop `customerID`, coerce `TotalCharges` to float, one-hot encode all categoricals, label-encode `Churn` (No→0, Yes→1).

---

## Running Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

Test coverage:
| File | What's tested |
|---|---|
| `test_preprocessing.py` | `_preprocess_telco()` — all edge cases |
| `test_trainer.py` | All 6 classifiers — metrics, scaler, label encoder |
| `test_drift.py` | PSI computation, alert thresholds, multi-feature drift |
| `test_mlflow_integration.py` | Run creation, metric logging, registry name |

---

## Docker

```bash
docker compose up --build
```

---

## Project Structure

```
customer-churn/
├── app/
│   ├── main.py                  # FastAPI entrypoint + router registration
│   ├── config.py                # Settings (pydantic-settings, reads .env)
│   ├── database.py              # SQLAlchemy async engine (SQLite / Postgres)
│   ├── models/
│   │   ├── training_execution.py  # ModelTrainingExecution ORM model
│   │   └── prediction_log.py      # PredictionLog ORM model (drift feed)
│   ├── schemas/
│   │   ├── training.py
│   │   ├── prediction.py
│   │   └── monitoring.py          # DriftReport, PredictionLogsResponse
│   ├── ml/
│   │   ├── preprocessing.py       # _preprocess_telco()
│   │   ├── trainer.py             # ModelTrainer + MLflow tracking + registry
│   │   ├── evaluation.py          # evaluate_classification()
│   │   ├── storage.py             # joblib save/load (local + S3)
│   │   ├── predictor.py           # run_prediction() + prediction logging
│   │   └── drift.py               # PSI computation + compute_feature_drift()
│   └── api/routes/
│       ├── datasets.py            # POST /datasets/telco-churn/train
│       ├── training.py            # GET  /train/{id}/status
│       ├── prediction.py          # POST /predict
│       ├── models.py              # GET  /models
│       └── monitoring.py          # GET  /monitoring/drift|predictions|summary
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_trainer.py
│   ├── test_drift.py
│   └── test_mlflow_integration.py
├── mlruns/                        # MLflow local tracking store (auto-created)
├── models/                        # joblib model artifacts (auto-created)
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .env                           # Not committed — see .gitignore
```

---

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///./churn.db` | DB connection string |
| `MODEL_STORAGE_PATH` | `./models` | Local model directory |
| `MLFLOW_TRACKING_URI` | `./mlruns` | MLflow tracking store |
| `MLFLOW_EXPERIMENT_NAME` | `telco-churn` | MLflow experiment name |
| `MLFLOW_F1_QUALITY_GATE` | `0.60` | Min F1 to promote to Production |
| `OPENAI_API_KEY` | _(empty)_ | GPT-4o NL inference (optional) |
| `USE_S3` | `false` | Enable S3 model storage |
| `SLACK_WEBHOOK_URL` | _(empty)_ | Training failure alerts (optional) |

---

## Key Design Decisions

- **Non-blocking training** — `BackgroundTasks` returns 202 immediately; poll `/train/{id}/status`
- **MLflow everywhere** — every run tracked; quality gate auto-promotes to Production; `mlflow_run_id` stored in DB
- **Drift-ready by default** — training reference distribution saved in metadata; every prediction logged for PSI analysis
- **Stateless serving** — models in `./models/` (or S3); any replica can serve any model
- **Strategy pattern** — `TRAINING_FUNCTIONS` dict — adding an algorithm = 1 line
- **Scale awareness** — SVM, KNN, Logistic Regression get `StandardScaler`; tree models skip it
- **LLM inference** — GPT-4o parses natural language queries into feature values (disabled gracefully without key)
