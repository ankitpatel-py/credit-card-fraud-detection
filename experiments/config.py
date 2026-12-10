import os

from src.config import BASE_DIR


# ==========================================
# STORAGE CONFIGURATION
# ==========================================

TRACKING_DIR = BASE_DIR / "tracking"

ARTIFACT_DIR = TRACKING_DIR / "artifacts"

TRACKING_DATABASE = TRACKING_DIR / "mlflow.db"


# ==========================================
# SERVER CONFIGURATION
# ==========================================

MLFLOW_HOST = "127.0.0.1"

MLFLOW_PORT = 5000

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"http://{MLFLOW_HOST}:{MLFLOW_PORT}"
)


# ==========================================
# EXPERIMENT NAMES
# ==========================================

SMOKE_EXPERIMENT = (
    "Fraud Detection - System Verification"
)

TRAINING_EXPERIMENT = (
    "Fraud Detection - Model Training"
)

EVALUATION_EXPERIMENT = (
    "Fraud Detection - Model Evaluation"
)

MONITORING_EXPERIMENT = (
    "Fraud Detection - Drift Monitoring"
)


# ==========================================
# MODEL REGISTRY
# ==========================================

REGISTERED_MODEL_NAME = (
    "CreditCardFraudDetector"
)
