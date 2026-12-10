from sqlalchemy import select, func

from database.models import (
    Prediction,
    Transaction
)

from monitoring.config import (
    MONITORED_FEATURES,
    SCORE_COLUMN,
    MAX_CURRENT_SAMPLE_SIZE
)

import pandas as pd


def get_monitoring_sample(
    db,
    predictor,
    sample_size=1000
):

    if not 1 <= sample_size <= MAX_CURRENT_SAMPLE_SIZE:

        raise ValueError("Invalid monitoring sample size")

    query = (

        select(

            Prediction.id,

            Prediction.fraud_probability,

            Prediction.is_fraud,

            Prediction.created_at,

            Transaction.transaction_features
        )

        .select_from(Prediction)

        .join(
            Transaction,
            Prediction.transaction_id == Transaction.id
        )

        .where(

            Prediction.model_name
            == predictor.model_name,

            Prediction.model_version
            == predictor.model_version,

            func.abs(
                Prediction.threshold
                - predictor.threshold
            ) <= 1e-12
        )

        .order_by(Prediction.id.desc())

        .limit(sample_size)
    )

    rows = db.execute(query).all()

    records = []

    for row in rows:

        record = dict(
            row.transaction_features
        )

        record[SCORE_COLUMN] = float(
            row.fraud_probability
        )

        records.append(record)

    df = pd.DataFrame(records).reindex(
        columns=MONITORED_FEATURES
    )

    timestamps = [
        row.created_at
        for row in rows
    ]

    metadata = {

        "requested_sample_size": sample_size,

        "actual_sample_size": len(rows),

        "sampling_method":
            "latest_compatible_predictions",

        "flagged_count": sum(
            row.is_fraud == 1
            for row in rows
        ),

        "legitimate_count": sum(
            row.is_fraud == 0
            for row in rows
        ),

        "window_start": (
            min(timestamps).isoformat()
            if timestamps
            else None
        ),

        "window_end": (
            max(timestamps).isoformat()
            if timestamps
            else None
        )
    }

    return df, metadata
