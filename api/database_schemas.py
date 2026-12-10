from datetime import datetime
from typing import Literal
from uuid import UUID
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class TransactionResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    request_id: UUID

    amount_usd: Decimal

    merchant_category: str
    channel: str

    created_at: datetime


class StoredPredictionResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    transaction_id: int

    fraud_probability: float

    is_fraud: int
    prediction: str

    threshold: float

    model_name: str
    model_version: str

    created_at: datetime


AlertStatus = Literal[
    "OPEN",
    "UNDER_REVIEW",
    "CONFIRMED",
    "DISMISSED"
]


class FraudAlertResponse(BaseModel):

    model_config = ConfigDict(
        from_attributes=True
    )

    id: int
    prediction_id: int

    status: AlertStatus

    created_at: datetime
    reviewed_at: datetime | None


class AlertStatusUpdate(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    status: AlertStatus


class AnalyticsResponse(BaseModel):

    total_transactions: int
    total_predictions: int

    legitimate_predictions: int
    fraud_predictions: int

    fraud_alert_rate_percent: float
    average_fraud_score: float

    total_transaction_amount_usd: float

    open_alerts: int
    under_review_alerts: int
    confirmed_alerts: int
    dismissed_alerts: int


class InvestigationResponse(BaseModel):

    alert: FraudAlertResponse

    prediction: StoredPredictionResponse

    transaction: TransactionResponse
