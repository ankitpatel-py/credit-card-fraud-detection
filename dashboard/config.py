import os


APP_TITLE = "Credit Card Fraud Detection"

APP_VERSION = "1.0.0"

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8001"
).rstrip("/")

REQUEST_TIMEOUT = 30

DEFAULT_PAGE_SIZE = 50

COLORS = {
    "primary": "#2563EB",
    "legitimate": "#16A34A",
    "fraud": "#DC2626",
    "warning": "#F59E0B",
    "under_review": "#3B82F6",
    "dismissed": "#64748B"
}


# Batch prediction configuration

MAX_UPLOAD_ROWS = 10_000

MAX_UPLOAD_MB = 10

DEFAULT_BATCH_SIZE = 500

MAX_BATCH_SIZE = 1000
