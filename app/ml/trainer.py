"""
ModelTrainer — dispatches training to one of 6 sklearn classifiers.

Architecture:
  - TRAINING_FUNCTIONS: strategy dict — one entry per algorithm.
  - ModelTrainer.train(): selects algorithm, fits, evaluates, returns model+metadata.
  - _squeeze_y(): 1-column DataFrame → Series for sklearn compatibility.

Classifiers supported (all binary classification):
  random_forest_classification
  gradient_boosting_classification
  logistic_regression_classification
  svm_classification
  decision_tree_classification
  knn_classification

MLflow integration:
  - Every train() call creates an MLflow run under the configured experiment.
  - Hyperparameters, evaluation metrics, and the sklearn model are logged.
  - The model is registered in the MLflow Model Registry.
  - Training feature distribution stats are saved in metadata for drift detection.
"""
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import mlflow
import mlflow.sklearn

from app.ml.evaluation import evaluate_classification
from app.config import settings

logger = logging.getLogger(__name__)


# ─── Strategy dict ────────────────────────────────────────────────────────────
# Adding a new algorithm = exactly one line here.

TRAINING_FUNCTIONS: Dict[str, Any] = {
    # ── Tree-based: not sensitive to feature scale ────────────────────────────
    "random_forest_classification": lambda: RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "gradient_boosting_classification": lambda: GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42
    ),
    "decision_tree_classification": lambda: DecisionTreeClassifier(
        class_weight="balanced", max_depth=8, random_state=42
    ),
    # ── Scale-sensitive: StandardScaler baked into Pipeline ──────────────────
    "logistic_regression_classification": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs"
        )),
    ]),
    "svm_classification": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            class_weight="balanced", kernel="rbf", probability=True, random_state=42
        )),
    ]),
    "knn_classification": lambda: Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ]),
}

# Hyperparameters logged per algorithm (for MLflow)
TRAINING_HYPERPARAMS: Dict[str, Dict[str, Any]] = {
    "random_forest_classification":     {"n_estimators": 100, "class_weight": "balanced", "random_state": 42},
    "gradient_boosting_classification": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 4, "random_state": 42},
    "logistic_regression_classification": {"scaler": "StandardScaler", "class_weight": "balanced", "max_iter": 1000, "solver": "lbfgs"},
    "svm_classification":               {"scaler": "StandardScaler", "class_weight": "balanced", "kernel": "rbf", "probability": True},
    "decision_tree_classification":     {"class_weight": "balanced", "max_depth": 8, "random_state": 42},
    "knn_classification":               {"scaler": "StandardScaler", "n_neighbors": 5},
}


def _squeeze_y(y: pd.DataFrame) -> pd.Series:
    """
    Convert a single-column DataFrame to a 1D Series.
    Sklearn classifiers expect 1D targets; for multi-target scenarios
    the 2D form is preserved.
    """
    if isinstance(y, pd.DataFrame):
        if y.shape[1] == 1:
            return y.iloc[:, 0]
    return y


def _compute_reference_stats(X: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute per-feature reference distribution statistics for drift detection.
    Stores min, max, mean, std, and 10 histogram bin edges + counts.
    """
    stats: Dict[str, Any] = {}
    for col in X.columns:
        arr = X[col].dropna().values.astype(float)
        counts, bin_edges = np.histogram(arr, bins=10)
        stats[col] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "histogram": {
                "counts": counts.tolist(),
                "bin_edges": bin_edges.tolist(),
            },
        }
    return stats


def _setup_mlflow() -> None:
    """Configure MLflow tracking URI and experiment (idempotent)."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


class ModelTrainer:
    """
    Orchestrates training of a single model.

    Usage:
        trainer = ModelTrainer(training_type="random_forest_classification")
        model, metadata, metrics = trainer.train(df, inputs, targets)
    """

    def __init__(self, training_type: str):
        if training_type not in TRAINING_FUNCTIONS:
            raise ValueError(
                f"Unknown training_type '{training_type}'. "
                f"Supported: {list(TRAINING_FUNCTIONS.keys())}"
            )
        self.training_type = training_type
        self.label_encoder = LabelEncoder()

    # ──────────────────────────────────────────────────────────────────────────

    def _select_numeric_features(self, df: pd.DataFrame, inputs: List[str]) -> List[str]:
        """
        Mirror the platform behaviour: only numeric columns are used as features.
        Categorical columns are silently dropped (OHE is the next-step improvement).
        """
        numeric_cols = df[inputs].select_dtypes(include=[np.number]).columns.tolist()
        dropped = set(inputs) - set(numeric_cols)
        if dropped:
            logger.info(
                "Dropped non-numeric columns (add OHE to include them): %s",
                sorted(dropped),
            )
        return numeric_cols

    def train(
        self, df: pd.DataFrame, inputs: List[str], targets: List[str]
    ) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
        """
        Full training pipeline with MLflow experiment tracking.

        Returns:
            model      — fitted sklearn estimator (Pipeline for scale-sensitive models)
            metadata   — dict with inputs, targets, label_encoder, metrics,
                         reference_stats (for drift detection), mlflow_run_id
            metrics    — dict with evaluation results
        """
        _setup_mlflow()

        registry_name = f"churn-{self.training_type}"

        with mlflow.start_run(run_name=f"{self.training_type}") as run:
            mlflow_run_id = run.info.run_id

            # ── Log algorithm + hyperparameters ───────────────────────────────
            mlflow.log_param("training_type", self.training_type)
            for param_name, param_val in TRAINING_HYPERPARAMS[self.training_type].items():
                mlflow.log_param(param_name, param_val)

            # 1. Select features
            numeric_inputs = self._select_numeric_features(df, inputs)
            logger.info(
                "[%s] Effective numeric features: %s", self.training_type, numeric_inputs
            )
            mlflow.log_param("n_features", len(numeric_inputs))
            mlflow.log_param("features", ",".join(numeric_inputs[:20]))  # truncate for readability

            # 2. Build X / y
            X = df[numeric_inputs].fillna(0)
            y_raw = df[targets[0]] if len(targets) == 1 else df[targets]
            y = _squeeze_y(pd.DataFrame(y_raw) if isinstance(y_raw, pd.Series) else y_raw)

            # 3. Encode target (LabelEncoder: "No"→0, "Yes"→1)
            y_enc = self.label_encoder.fit_transform(y)
            logger.info(
                "Target classes: %s → %s",
                self.label_encoder.classes_.tolist(),
                list(range(len(self.label_encoder.classes_))),
            )

            # 3b. Compute reference distribution stats (before any scaling)
            reference_stats = _compute_reference_stats(X)

            # 4. Train / test split (80/20 stratified)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
            )
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))

            # 5. Fit model (Pipeline handles scaling internally for scale-sensitive classifiers)
            model = TRAINING_FUNCTIONS[self.training_type]()
            logger.info("Fitting %s ...", model.__class__.__name__)
            model.fit(X_train, y_train)

            # 7. Predict
            y_pred = model.predict(X_test)
            y_prob: Optional[np.ndarray] = None
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]

            # 8. Evaluate
            metrics = evaluate_classification(y_test, y_pred, y_prob)
            logger.info(
                "[%s] accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
                self.training_type,
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
            )

            # ── Log evaluation metrics to MLflow ──────────────────────────────
            loggable = {k: v for k, v in metrics.items()
                        if isinstance(v, (int, float)) and k != "confusion_matrix"}
            mlflow.log_metrics(loggable)

            # ── Log the sklearn model + register in registry ──────────────────
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=registry_name,
            )
            logger.info("[MLflow] Run=%s | Registered model='%s'", mlflow_run_id, registry_name)

            # ── Quality gate: promote to Production if F1 ≥ threshold ─────────
            f1 = metrics.get("f1", 0.0)
            if f1 >= settings.mlflow_f1_quality_gate:
                _promote_to_production(registry_name, mlflow_run_id, f1)
            else:
                logger.info(
                    "[MLflow] F1=%.4f < %.2f — model stays in Staging (not promoted to Production)",
                    f1, settings.mlflow_f1_quality_gate,
                )

            # 9. Build metadata payload (stored alongside model.pkl)
            metadata: Dict[str, Any] = {
                "training_type": self.training_type,
                "inputs": numeric_inputs,
                "targets": targets,
                "label_encoder": self.label_encoder,
                # scaler is now baked into the Pipeline for scale-sensitive models;
                # no separate scaler entry needed — model.predict() handles it.
                "classes": self.label_encoder.classes_.tolist(),
                "metrics": metrics,
                "feature_importances": _get_feature_importances(model, numeric_inputs),
                "reference_stats": reference_stats,   # ← Used by drift monitoring
                "mlflow_run_id": mlflow_run_id,
                "mlflow_registry_name": registry_name,
            }

        return model, metadata, metrics


# ─── MLflow Registry helpers ──────────────────────────────────────────────────

def _promote_to_production(registry_name: str, run_id: str, f1: float) -> None:
    """
    Find the latest model version for this run and transition it to Production.
    Previous Production versions are archived automatically by MLflow.
    """
    try:
        client = mlflow.tracking.MlflowClient()
        # Find the version that was just registered for this run
        versions = client.search_model_versions(f"name='{registry_name}'")
        matching = [v for v in versions if v.run_id == run_id]
        if not matching:
            logger.warning("[MLflow] No model version found for run_id=%s", run_id)
            return
        # Take the latest version (highest version number)
        latest = max(matching, key=lambda v: int(v.version))
        client.transition_model_version_stage(
            name=registry_name,
            version=latest.version,
            stage="Production",
            archive_existing_versions=True,
        )
        logger.info(
            "[MLflow] ✅ Promoted %s v%s to Production (F1=%.4f)",
            registry_name, latest.version, f1,
        )
    except Exception as e:
        logger.warning("[MLflow] Registry promotion failed (non-fatal): %s", e)


def load_model_from_registry(model_name: str, stage: str = "Production") -> Any:
    """
    Load a model directly from the MLflow Model Registry.
    Usage: model = load_model_from_registry("churn-random_forest_classification")
    """
    _setup_mlflow()
    model_uri = f"models:/{model_name}/{stage}"
    logger.info("[MLflow] Loading model from registry: %s", model_uri)
    return mlflow.sklearn.load_model(model_uri)


# ─── Utilities ────────────────────────────────────────────────────────────────

def _get_feature_importances(model: Any, feature_names: List[str]) -> Optional[Dict[str, float]]:
    """Extract feature importance if the model supports it.
    Handles both raw estimators and sklearn Pipeline objects.
    """
    # Unwrap Pipeline to reach the underlying estimator
    estimator = model.named_steps["clf"] if isinstance(model, Pipeline) else model

    if hasattr(estimator, "feature_importances_"):
        return dict(zip(feature_names, estimator.feature_importances_.tolist()))
    if hasattr(estimator, "coef_"):
        # Logistic Regression / linear SVM: use absolute coefficients
        coef = np.abs(estimator.coef_[0]) if estimator.coef_.ndim > 1 else np.abs(estimator.coef_)
        return dict(zip(feature_names, (coef / coef.sum()).tolist()))
    return None
