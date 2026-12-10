import pandas as pd


ALLOWED_TRANSITIONS = {
    "OPEN": ("UNDER_REVIEW",),

    "UNDER_REVIEW": (
        "CONFIRMED",
        "DISMISSED"
    ),

    "CONFIRMED": (),

    "DISMISSED": ()
}


def allowed_transitions(status):

    return ALLOWED_TRANSITIONS.get(
        status,
        ()
    )


def prepare_alerts(records):

    rows = []

    for record in records:

        alert = record["alert"]

        prediction = record["prediction"]

        transaction = record["transaction"]

        rows.append({

            "alert_id": alert["id"],

            "prediction_id": prediction["id"],

            "transaction_id": transaction["id"],

            "status": alert["status"],

            "fraud_score_percent": (
                prediction["fraud_probability"] * 100
            ),

            "threshold_percent": (
                prediction["threshold"] * 100
            ),

            "amount_usd": float(
                transaction["amount_usd"]
            ),

            "merchant_category":
                transaction["merchant_category"],

            "channel": transaction["channel"],

            "model_version":
                prediction["model_version"],

            "created_at": alert["created_at"],

            "reviewed_at": alert["reviewed_at"]
        })

    df = pd.DataFrame(rows)

    if df.empty:

        return df

    for column in [
        "created_at",
        "reviewed_at"
    ]:

        df[column] = (
            pd.to_datetime(
                df[column],
                utc=True
            )
            .dt.tz_convert("Asia/Kolkata")
        )

    return df


def investigation_metrics(summary):

    opened = summary["open_alerts"]

    reviewing = summary["under_review_alerts"]

    confirmed = summary["confirmed_alerts"]

    dismissed = summary["dismissed_alerts"]

    resolved = confirmed + dismissed

    total = (
        opened
        + reviewing
        + resolved
    )

    resolution_rate = (
        resolved / total * 100
        if total > 0
        else 0.0
    )

    confirmation_rate = (
        confirmed / resolved * 100
        if resolved > 0
        else None
    )

    return {
        "total": total,

        "pending": opened + reviewing,

        "resolved": resolved,

        "resolution_rate": resolution_rate,

        "confirmation_rate": confirmation_rate
    }
