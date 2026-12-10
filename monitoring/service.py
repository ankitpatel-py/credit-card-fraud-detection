from datetime import datetime, timezone

import pandas as pd

from src.config import BINARY_FEATURES

from monitoring.config import (
    SCORE_COLUMN,
    MIN_CURRENT_SAMPLE_SIZE
)

from monitoring.drift_engine import detect_drift


def normalize_discrete_features(df):

    df = df.copy()

    # Keep Boolean and integer representations
    # consistent across CSV and JSONB data.

    for feature in BINARY_FEATURES:

        df[feature] = (

            df[feature]

            .astype("string")

            .str.strip()

            .str.lower()

            .replace({

                "true": "1",

                "false": "0",

                "1.0": "1",

                "0.0": "0"
            })
        )

    # Avoid treating 1 and 1.0 as different days.

    df["day_of_week"] = pd.to_numeric(

        df["day_of_week"],

        errors="coerce"
    ).astype("Float64")

    return df


def generate_monitoring_report(
    reference_manager,
    current,
    sample_metadata
):

    if current.empty:

        raise ValueError(
            "No compatible current observations"
        )

    reference_manager.verify_model_file()

    reference = normalize_discrete_features(
        reference_manager.get_data()
    )

    current = normalize_discrete_features(
        current
    )

    metadata = reference_manager.get_metadata()

    report = detect_drift(

        reference,

        current
    )

    # ==========================================
    # PREDICTION DRIFT
    # ==========================================

    reference_scores = reference[SCORE_COLUMN]

    current_scores = current[SCORE_COLUMN]

    reference_rate = float(

        (
            reference_scores
            >= metadata["threshold"]
        ).mean()

        * 100
    )

    current_rate = float(

        sample_metadata["flagged_count"]

        / len(current)

        * 100
    )

    score_drift = next(

        item

        for item in report["features"]

        if item["feature"] == SCORE_COLUMN
    )

    report["prediction_drift"] = {

        "psi": score_drift["psi"],

        "ks_statistic":
            score_drift["ks_statistic"],

        "status": score_drift["status"],

        "reference_alert_rate_percent":
            reference_rate,

        "current_alert_rate_percent":
            current_rate,

        "alert_rate_change_pp":
            current_rate - reference_rate,

        "reference_mean_score": float(
            reference_scores.mean()
        ),

        "current_mean_score": float(
            current_scores.mean()
        )
    }

    # ==========================================
    # INPUT FEATURE DRIFT
    # ==========================================

    inputs = [

        item

        for item in report["features"]

        if item["feature"] != SCORE_COLUMN
    ]

    report["input_drift"] = {

        "feature_count": len(inputs),

        "stable_count": sum(
            item["status"] == "STABLE"
            for item in inputs
        ),

        "moderate_count": sum(
            item["status"] == "MODERATE"
            for item in inputs
        ),

        "significant_count": sum(
            item["status"] == "SIGNIFICANT"
            for item in inputs
        )
    }

    # ==========================================
    # MONITORING STATUS
    # ==========================================

    if not report["sufficient_sample"]:

        status = "INSUFFICIENT_SAMPLE"

    elif report["significant_count"] > 0:

        status = "SIGNIFICANT_DRIFT"

    elif report["moderate_count"] > 0:

        status = "MODERATE_DRIFT"

    else:

        status = "STABLE"

    report["overall_status"] = status

    report["minimum_current_sample_size"] = (
        MIN_CURRENT_SAMPLE_SIZE
    )

    report["reference_metadata"] = metadata

    report["current_sample"] = sample_metadata

    report["generated_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    report["warnings"] = [

        "Current records may contain selected "
        "or synthetic demonstration transactions.",

        "Drift does not establish model accuracy "
        "degradation or concept drift.",

        "PSI thresholds are operational heuristics."
    ]

    if not report["sufficient_sample"]:

        report["warnings"].append(

            "Current sample is below the "
            "configured monitoring minimum."
        )

    return report
