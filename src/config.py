from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Directory paths
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
LOG_DIR = BASE_DIR / "logs"
TRAIN_DATA_PATH = DATA_DIR / "train.csv"
TEST_DATA_PATH = DATA_DIR / "test.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
# Model path
MODEL_PATH = MODEL_DIR / "final_fraud_model.joblib"

# Model version
MODEL_VERSION = "1.0.0"

# Original input features
INPUT_FEATURES = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch"
]

BINARY_FEATURES = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch"
]

ENGINEERED_FEATURES = [
    "amount_balance_ratio",
    "transaction_velocity",
    "security_risk_count",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "amount_merchant_risk",
    "geographic_risk_score",
    "high_cvv_retry"
]