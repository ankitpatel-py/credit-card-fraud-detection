import uuid

from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from database.models import (
    Transaction,
    Prediction,
    FraudAlert
)


class InvalidAlertTransition(ValueError):
    pass


# ==========================================
# SAVE TRANSACTION AND PREDICTION
# ==========================================

def save_prediction(
    db: Session,
    features: dict,
    result: dict,
    request_id: uuid.UUID
):

    transaction = Transaction(
        request_id=request_id,

        amount_usd=Decimal(
            str(features["amount_usd"])
        ),

        merchant_category=features[
            "merchant_category"
        ],

        channel=features["channel"],

        transaction_features=features
    )

    db.add(transaction)
    db.flush()

    prediction = Prediction(
        transaction_id=transaction.id,

        fraud_probability=float(
            result["fraud_probability"]
        ),

        is_fraud=int(result["is_fraud"]),

        prediction=result["prediction"],

        threshold=float(result["threshold"]),

        model_name=result["model"],

        model_version=result["model_version"]
    )

    db.add(prediction)
    db.flush()

    alert = None

    if prediction.is_fraud == 1:

        alert = FraudAlert(
            prediction_id=prediction.id,
            status="OPEN"
        )

        db.add(alert)
        db.flush()

    return {
        "transaction_id": transaction.id,
        "prediction_id": prediction.id,
        "alert_id": alert.id if alert else None
    }


# ==========================================
# TRANSACTION HISTORY
# ==========================================

def get_transactions(
    db: Session,
    limit: int = 50,
    offset: int = 0
):

    statement = (
        select(Transaction)
        .order_by(
            Transaction.created_at.desc(),
            Transaction.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(statement).all()


def get_transaction(
    db: Session,
    transaction_id: int
):

    return db.get(
        Transaction,
        transaction_id
    )


# ==========================================
# PREDICTION HISTORY
# ==========================================

def get_predictions(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    is_fraud: int | None = None
):

    statement = select(Prediction)

    if is_fraud is not None:

        statement = statement.where(
            Prediction.is_fraud == is_fraud
        )

    statement = (
        statement
        .order_by(
            Prediction.created_at.desc(),
            Prediction.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(statement).all()


# ==========================================
# FRAUD ALERTS
# ==========================================

def get_alerts(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    status: str | None = None
):

    statement = select(FraudAlert)

    if status is not None:

        statement = statement.where(
            FraudAlert.status == status
        )

    statement = (
        statement
        .order_by(
            FraudAlert.created_at.desc(),
            FraudAlert.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(statement).all()


# ==========================================
# UPDATE FRAUD ALERT STATUS
# ==========================================

def update_alert_status(
    db: Session,
    alert_id: int,
    new_status: str
):

    statement = (
        select(FraudAlert)
        .where(FraudAlert.id == alert_id)
        .with_for_update()
    )

    alert = db.scalars(
        statement
    ).one_or_none()

    if alert is None:
        return None

    allowed_transitions = {
        "OPEN": {"UNDER_REVIEW"},
        "UNDER_REVIEW": {
            "CONFIRMED",
            "DISMISSED"
        },
        "CONFIRMED": set(),
        "DISMISSED": set()
    }

    if new_status == alert.status:
        return alert

    if new_status not in allowed_transitions[
        alert.status
    ]:

        raise InvalidAlertTransition(
            f"Cannot change alert from "
            f"{alert.status} to {new_status}"
        )

    alert.status = new_status

    if new_status in {
        "CONFIRMED",
        "DISMISSED"
    }:

        alert.reviewed_at = datetime.now(
            timezone.utc
        )

    db.flush()

    return alert


# ==========================================
# ANALYTICS
# ==========================================

def get_analytics_summary(db: Session):

    total_transactions = db.scalar(
        select(func.count(Transaction.id))
    )

    total_predictions, flagged_predictions, avg_score = (
        db.execute(
            select(
                func.count(Prediction.id),

                func.coalesce(
                    func.sum(Prediction.is_fraud),
                    0
                ),

                func.coalesce(
                    func.avg(
                        Prediction.fraud_probability
                    ),
                    0
                )
            )
        ).one()
    )

    total_amount = db.scalar(
        select(
            func.coalesce(
                func.sum(Transaction.amount_usd),
                0
            )
        )
    )

    alert_counts = dict(
        db.execute(
            select(
                FraudAlert.status,
                func.count(FraudAlert.id)
            )
            .group_by(FraudAlert.status)
        ).all()
    )

    alert_rate = (
        flagged_predictions / total_predictions
        if total_predictions > 0
        else 0
    )

    return {
        "total_transactions": int(total_transactions),

        "total_predictions": int(total_predictions),

        "legitimate_predictions": int(
            total_predictions - flagged_predictions
        ),

        "fraud_predictions": int(
            flagged_predictions
        ),

        "fraud_alert_rate_percent": round(
            alert_rate * 100,
            4
        ),

        "average_fraud_score": float(avg_score),

        "total_transaction_amount_usd": float(
            total_amount
        ),

        "open_alerts": alert_counts.get(
            "OPEN", 0
        ),

        "under_review_alerts": alert_counts.get(
            "UNDER_REVIEW", 0
        ),

        "confirmed_alerts": alert_counts.get(
            "CONFIRMED", 0
        ),

        "dismissed_alerts": alert_counts.get(
            "DISMISSED", 0
        )
    }


# ==========================================
# INVESTIGATION QUEUE
# ==========================================

def investigation_query():

    return (
        select(
            FraudAlert,
            Prediction,
            Transaction
        )
        .join(
            Prediction,
            FraudAlert.prediction_id == Prediction.id
        )
        .join(
            Transaction,
            Prediction.transaction_id == Transaction.id
        )
    )


def format_investigation(row):

    alert, prediction, transaction = row

    return {
        "alert": alert,
        "prediction": prediction,
        "transaction": transaction
    }


def get_investigation_queue(
    db: Session,
    limit: int = 25,
    offset: int = 0,
    status: str | None = None,
    sort_by: str = "highest_score"
):

    statement = investigation_query()

    if status is not None:

        statement = statement.where(
            FraudAlert.status == status
        )

    sorting = {
        "highest_score": (
            Prediction.fraud_probability.desc(),
            FraudAlert.id.desc()
        ),

        "newest": (
            FraudAlert.created_at.desc(),
            FraudAlert.id.desc()
        ),

        "oldest": (
            FraudAlert.created_at.asc(),
            FraudAlert.id.asc()
        ),

        "highest_amount": (
            Transaction.amount_usd.desc(),
            FraudAlert.id.desc()
        )
    }

    if sort_by not in sorting:

        raise ValueError(
            "Invalid investigation sorting option."
        )

    statement = (
        statement
        .order_by(*sorting[sort_by])
        .offset(offset)
        .limit(limit)
    )

    rows = db.execute(statement).all()

    return [
        format_investigation(row)
        for row in rows
    ]


def get_investigation_details(
    db: Session,
    alert_id: int
):

    statement = (
        investigation_query()
        .where(FraudAlert.id == alert_id)
    )

    row = db.execute(
        statement
    ).one_or_none()

    if row is None:

        return None

    return format_investigation(row)
