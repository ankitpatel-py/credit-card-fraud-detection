from __future__ import annotations

import uuid

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Integer,
    String,
    Float,
    Numeric,
    DateTime,
    ForeignKey,
    CheckConstraint,
    Index,
    Uuid,
    func
)

from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


# ==========================================
# TABLE 1: TRANSACTIONS
# ==========================================

class Transaction(Base):

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        index=True,
        nullable=False
    )

    amount_usd: Mapped[Decimal] = mapped_column(
        Numeric(18, 2),
        nullable=False
    )

    merchant_category: Mapped[str] = mapped_column(
        String(50),
        nullable=False
    )

    channel: Mapped[str] = mapped_column(
        String(30),
        nullable=False
    )

    transaction_features: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True
    )

    # One transaction can have multiple predictions

    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="transaction"
    )

    __table_args__ = (
        CheckConstraint(
            "amount_usd >= 0",
            name="ck_transaction_amount"
        ),
    )


# ==========================================
# TABLE 2: PREDICTIONS
# ==========================================

class Prediction(Base):

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    transaction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("transactions.id"),
        nullable=False,
        index=True
    )

    fraud_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    is_fraud: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    prediction: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    model_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False
    )

    model_version: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True
    )

    transaction: Mapped[Transaction] = relationship(
        back_populates="predictions"
    )

    fraud_alert: Mapped[FraudAlert | None] = relationship(
        back_populates="prediction",
        uselist=False
    )

    __table_args__ = (

        CheckConstraint(
            "fraud_probability >= 0 AND fraud_probability <= 1",
            name="ck_fraud_probability"
        ),

        CheckConstraint(
            "threshold >= 0 AND threshold <= 1",
            name="ck_prediction_threshold"
        ),

        CheckConstraint(
            "is_fraud IN (0, 1)",
            name="ck_prediction_binary"
        ),

        CheckConstraint(
            """
            (is_fraud = 0 AND prediction = 'Legitimate')
            OR
            (is_fraud = 1 AND prediction = 'Fraud Alert')
            """,
            name="ck_prediction_label"
        ),

        CheckConstraint(
            """
            (is_fraud = 1 AND fraud_probability >= threshold)
            OR
            (is_fraud = 0 AND fraud_probability < threshold)
            """,
            name="ck_prediction_decision"
        ),

        Index(
            "ix_predictions_fraud_created",
            "is_fraud",
            "created_at"
        ),

    )


# ==========================================
# TABLE 3: FRAUD ALERTS
# ==========================================

class FraudAlert(Base):

    __tablename__ = "fraud_alerts"

    id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    prediction_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("predictions.id"),
        unique=True,
        nullable=False
    )

    status: Mapped[str] = mapped_column(
        String(20),
        server_default="OPEN",
        nullable=False,
        index=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )

    prediction: Mapped[Prediction] = relationship(
        back_populates="fraud_alert"
    )

    __table_args__ = (

        CheckConstraint(
            """
            status IN (
                'OPEN',
                'UNDER_REVIEW',
                'CONFIRMED',
                'DISMISSED'
            )
            """,
            name="ck_fraud_alert_status"
        ),

        CheckConstraint(
            """
            (
                status IN ('CONFIRMED', 'DISMISSED')
                AND reviewed_at IS NOT NULL
            )
            OR
            (
                status IN ('OPEN', 'UNDER_REVIEW')
                AND reviewed_at IS NULL
            )
            """,
            name="ck_fraud_alert_review"
        ),

    )
