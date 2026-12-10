from src.config import (
    DATA_DIR,
    INPUT_FEATURES,
    BINARY_FEATURES
)


MONITORING_DIR = DATA_DIR / "monitoring"

REFERENCE_PATH = (
    MONITORING_DIR / "reference_distribution.joblib"
)

REFERENCE_SAMPLE_SIZE = 10000

RANDOM_STATE = 42

DEFAULT_BINS = 10

MIN_CURRENT_SAMPLE_SIZE = 100

MAX_CURRENT_SAMPLE_SIZE = 10000

PSI_WARNING_THRESHOLD = 0.10

PSI_DRIFT_THRESHOLD = 0.25

SMOOTHING_EPSILON = 1e-6


CATEGORICAL_FEATURES = [

    "merchant_category",

    "card_type",

    "auth_method",

    "channel",

    "device_type",

    "day_of_week"
]


DISCRETE_FEATURES = [

    *CATEGORICAL_FEATURES,

    *BINARY_FEATURES
]


NUMERICAL_FEATURES = [

    feature

    for feature in INPUT_FEATURES

    if feature not in DISCRETE_FEATURES
]


SCORE_COLUMN = "fraud_probability"


MONITORED_FEATURES = [

    *NUMERICAL_FEATURES,

    *DISCRETE_FEATURES,

    SCORE_COLUMN
]
