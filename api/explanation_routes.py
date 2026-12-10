import logging
import math

from typing import Annotated

from fastapi import (
    APIRouter,
    Request,
    Depends,
    HTTPException
)

from sqlalchemy.orm import Session

from database.connection import get_db

from database.models import (
    FraudAlert,
    Prediction,
    Transaction
)

from api.schemas import TransactionInput
from api.explanation_schemas import ExplanationResponse


router = APIRouter(
    tags=["Model Explainability"]
)

logger = logging.getLogger(
    "fraud_api.explanation"
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


@router.post(
    "/explain",
    response_model=ExplanationResponse
)
def explain_transaction(
    transaction: TransactionInput,
    request: Request
):

    try:

        with request.app.state.prediction_lock:

            return request.app.state.explainer.explain(
                transaction.model_dump()
            )

    except Exception:

        logger.error(
            "Transaction explanation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to explain transaction"
        )


@router.get(
    "/explain/alert/{alert_id}",
    response_model=ExplanationResponse
)
def explain_alert(
    alert_id: int,
    request: Request,
    db: DatabaseSession
):

    alert = db.get(
        FraudAlert,
        alert_id
    )

    if alert is None:

        raise HTTPException(
            status_code=404,
            detail="Fraud alert not found"
        )

    prediction = db.get(
        Prediction,
        alert.prediction_id
    )

    if prediction is None:

        raise HTTPException(
            status_code=500,
            detail="Associated prediction unavailable"
        )

    transaction = db.get(
        Transaction,
        prediction.transaction_id
    )

    if transaction is None:

        raise HTTPException(
            status_code=500,
            detail="Associated transaction unavailable"
        )

    predictor = request.app.state.predictor

    # Verify historical model compatibility

    if (
        prediction.model_version
        != predictor.model_version

        or prediction.model_name
        != predictor.model_name

        or not math.isclose(
            prediction.threshold,
            predictor.threshold,
            abs_tol=1e-12,
            rel_tol=0
        )
    ):

        raise HTTPException(
            status_code=409,
            detail="Original model configuration unavailable"
        )

    try:

        features = (
            TransactionInput
            .model_validate(
                transaction.transaction_features
            )
            .model_dump()
        )

        with request.app.state.prediction_lock:

            result = (
                request.app.state.explainer
                .explain(features)
            )

    except Exception:

        logger.error(
            "Stored alert explanation failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to explain fraud alert"
        )

    # Verify consistency with stored prediction

    if (
        not math.isclose(
            result["fraud_probability"],
            prediction.fraud_probability,
            abs_tol=1e-6,
            rel_tol=1e-6
        )

        or result["is_fraud"] != prediction.is_fraud
    ):

        raise HTTPException(
            status_code=409,
            detail="Explanation differs from stored prediction"
        )

    return result
