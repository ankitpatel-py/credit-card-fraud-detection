import uuid
import logging
import pandas as pd

from typing import Annotated

from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    Depends
)

from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from database.connection import get_db
from database.repository import save_prediction

from api.schemas import (
    TransactionInput,
    PredictionResponse,
    BatchTransactionInput,
    BatchPredictionResponse
)


router = APIRouter()

logger = logging.getLogger(
    "fraud_api.routes"
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


# ==========================================
# HOME ENDPOINT
# ==========================================

@router.get("/")
def home():

    return {
        "application": (
            "Credit Card Fraud Detection API"
        ),
        "version": "1.0.0",
        "status": "Running",
        "documentation": "/docs"
    }


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@router.get("/health")
def health(
    request: Request,
    db: DatabaseSession
):

    predictor = getattr(
        request.app.state,
        "predictor",
        None
    )

    if predictor is None:

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    try:

        db.execute(text("SELECT 1"))

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Database unavailable"
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "database_connected": True
    }


# ==========================================
# MODEL INFORMATION
# ==========================================

@router.get("/model/info")
def model_info(request: Request):

    return (
        request.app.state.predictor
        .get_model_info()
    )


# ==========================================
# SINGLE TRANSACTION PREDICTION
# ==========================================

@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    transaction: TransactionInput,
    request: Request,
    db: DatabaseSession
):

    predictor = request.app.state.predictor

    request_id = uuid.UUID(
        request.state.request_id
    )

    try:

        features = transaction.model_dump()

        # ML inference

        with request.app.state.prediction_lock:

            result = predictor.predict_single(
                features
            )

        response = (
            PredictionResponse.model_validate(
                result
            )
        )

        # Atomic database transaction

        with db.begin():

            record = save_prediction(
                db=db,
                features=features,
                result=result,
                request_id=request_id
            )

        logger.info(
            "request_id=%s transaction_id=%s "
            "prediction_id=%s alert_id=%s",
            request_id,
            record["transaction_id"],
            record["prediction_id"],
            record["alert_id"]
        )

        return response

    except SQLAlchemyError:

        logger.error(
            "request_id=%s database_write_failed",
            request_id
        )

        raise HTTPException(
            status_code=503,
            detail="Prediction could not be stored"
        )

    except Exception:

        logger.error(
            "request_id=%s prediction_failed",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )


# ==========================================
# BATCH PREDICTION
# ==========================================

@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
def predict_batch(
    batch: BatchTransactionInput,
    request: Request,
    db: DatabaseSession
):

    predictor = request.app.state.predictor

    request_id = uuid.UUID(
        request.state.request_id
    )

    try:

        transactions = [
            transaction.model_dump()
            for transaction in batch.transactions
        ]

        df = pd.DataFrame(transactions)

        # Perform batch inference

        with request.app.state.prediction_lock:

            results = predictor.predict_batch(df)

        predictions = []

        for row in results.to_dict(
            orient="records"
        ):

            predictions.append({
                "fraud_probability": float(
                    row["fraud_probability"]
                ),

                "is_fraud": int(
                    row["is_fraud"]
                ),

                "prediction": row["prediction"],

                "threshold": predictor.threshold,

                "model": predictor.model_name,

                "model_version": (
                    predictor.model_version
                )
            })

        fraud_count = int(
            results["is_fraud"].sum()
        )

        response = (
            BatchPredictionResponse.model_validate({
                "total_transactions": len(results),

                "legitimate_count": (
                    len(results) - fraud_count
                ),

                "fraud_alert_count": fraud_count,

                "predictions": predictions
            })
        )

        # Store entire batch atomically

        with db.begin():

            for features, result in zip(
                transactions,
                predictions,
                strict=True
            ):

                save_prediction(
                    db=db,
                    features=features,
                    result=result,
                    request_id=request_id
                )

        logger.info(
            "request_id=%s batch_size=%s "
            "fraud_alerts=%s",
            request_id,
            len(transactions),
            fraud_count
        )

        return response

    except SQLAlchemyError:

        logger.error(
            "request_id=%s batch_database_write_failed",
            request_id
        )

        raise HTTPException(
            status_code=503,
            detail="Batch predictions could not be stored"
        )

    except Exception:

        logger.error(
            "request_id=%s batch_prediction_failed",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )
