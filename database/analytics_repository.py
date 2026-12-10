from sqlalchemy import text


# Shared database join

BASE_QUERY = """
    FROM predictions AS p

    JOIN transactions AS t
        ON p.transaction_id = t.id

    LEFT JOIN fraud_alerts AS a
        ON a.prediction_id = p.id
"""


def execute_rows(db, query):

    result = db.execute(
        text(query)
    ).mappings().all()

    return [
        dict(row)
        for row in result
    ]


def add_risk_metrics(rows):

    for row in rows:

        total = row["total_transactions"]

        flagged = row["flagged_transactions"]

        row["alert_rate_percent"] = (
            flagged / total * 100
            if total else 0.0
        )

        row["total_amount_usd"] = float(
            row["total_amount_usd"]
        )

        row["flagged_amount_usd"] = float(
            row["flagged_amount_usd"]
        )

        row["average_fraud_score"] = float(
            row["average_fraud_score"]
        )

    return rows


# ==========================================
# MERCHANT AND CHANNEL ANALYTICS
# ==========================================

def get_grouped_risk(db, group_by):

    allowed_groups = {
        "merchant": "t.merchant_category",
        "channel": "t.channel"
    }

    if group_by not in allowed_groups:

        raise ValueError(
            "Unsupported grouping option"
        )

    column = allowed_groups[group_by]

    query = f"""
        SELECT

            {column} AS category,

            COUNT(*) AS total_transactions,

            COUNT(*) FILTER (
                WHERE p.is_fraud = 1
            ) AS flagged_transactions,

            SUM(t.amount_usd)
                AS total_amount_usd,

            COALESCE(
                SUM(t.amount_usd) FILTER (
                    WHERE p.is_fraud = 1
                ),
                0
            ) AS flagged_amount_usd,

            AVG(p.fraud_probability)
                AS average_fraud_score

        {BASE_QUERY}

        GROUP BY {column}

        ORDER BY
            (
                COUNT(*) FILTER (
                    WHERE p.is_fraud = 1
                )
            )::float / COUNT(*) DESC,

            category ASC
    """

    return add_risk_metrics(
        execute_rows(db, query)
    )


# ==========================================
# FINANCIAL EXPOSURE
# ==========================================

def get_financial_exposure(db):

    query = f"""
        SELECT

            COUNT(*) AS total_transactions,

            COUNT(*) FILTER (
                WHERE p.is_fraud = 1
            ) AS flagged_transactions,

            COALESCE(
                SUM(t.amount_usd), 0
            ) AS total_amount_usd,

            COALESCE(
                SUM(t.amount_usd) FILTER (
                    WHERE p.is_fraud = 1
                ),
                0
            ) AS flagged_amount_usd,

            COALESCE(
                SUM(t.amount_usd) FILTER (
                    WHERE a.status IN (
                        'OPEN',
                        'UNDER_REVIEW'
                    )
                ),
                0
            ) AS pending_amount_usd,

            COALESCE(
                SUM(t.amount_usd) FILTER (
                    WHERE a.status = 'CONFIRMED'
                ),
                0
            ) AS confirmed_amount_usd,

            COALESCE(
                SUM(t.amount_usd) FILTER (
                    WHERE a.status = 'DISMISSED'
                ),
                0
            ) AS dismissed_amount_usd

        {BASE_QUERY}
    """

    result = execute_rows(db, query)[0]

    for key in [
        "total_amount_usd",
        "flagged_amount_usd",
        "pending_amount_usd",
        "confirmed_amount_usd",
        "dismissed_amount_usd"
    ]:

        result[key] = float(result[key])

    total = result["total_amount_usd"]

    result["exposure_ratio_percent"] = (
        result["flagged_amount_usd"]
        / total * 100
        if total else 0.0
    )

    return result


# ==========================================
# TEMPORAL RISK ANALYTICS
# ==========================================

def get_temporal_risk(db):

    query = f"""
        SELECT

            (
                t.transaction_features
                ->> 'day_of_week'
            )::integer AS day_of_week,

            (
                t.transaction_features
                ->> 'time_of_day_hour'
            )::integer AS hour,

            COUNT(*) AS total_transactions,

            COUNT(*) FILTER (
                WHERE p.is_fraud = 1
            ) AS flagged_transactions,

            AVG(p.fraud_probability)
                AS average_fraud_score

        {BASE_QUERY}

        GROUP BY 1, 2

        ORDER BY 1, 2
    """

    rows = execute_rows(db, query)

    for row in rows:

        row["alert_rate_percent"] = (
            row["flagged_transactions"]
            / row["total_transactions"] * 100
        )

    return rows


# ==========================================
# MODEL SCORE SEGMENTATION
# ==========================================

def get_risk_segments(db):

    query = f"""
        WITH segmented AS (

            SELECT

                p.fraud_probability AS score,

                p.is_fraud,

                t.amount_usd,

                CASE

                    WHEN p.fraud_probability < 0.01
                        THEN 1

                    WHEN p.fraud_probability < 0.05
                        THEN 2

                    WHEN p.fraud_probability < 0.20
                        THEN 3

                    WHEN p.fraud_probability < 0.50
                        THEN 4

                    ELSE 5

                END AS band

            {BASE_QUERY}
        )

        SELECT

            band,

            COUNT(*) AS total_transactions,

            COUNT(*) FILTER (
                WHERE is_fraud = 1
            ) AS flagged_transactions,

            SUM(amount_usd) AS total_amount_usd,

            COALESCE(
                SUM(amount_usd) FILTER (
                    WHERE is_fraud = 1
                ),
                0
            ) AS flagged_amount_usd,

            AVG(score) AS average_fraud_score

        FROM segmented

        GROUP BY band

        ORDER BY band
    """

    labels = {
        1: "0% to <1%",
        2: "1% to <5%",
        3: "5% to <20%",
        4: "20% to <50%",
        5: "50% to 100%"
    }

    rows = add_risk_metrics(
        execute_rows(db, query)
    )

    for row in rows:

        row["score_band"] = labels[
            row["band"]
        ]

    return rows
