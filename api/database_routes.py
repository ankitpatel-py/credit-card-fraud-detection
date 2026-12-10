from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy.orm import Session

from database.connection import get_db

from database.repository import (
    get_transactions,
    get_transaction,
    get_predictions,
    get_alerts,
    update_alert_status,
    get_analytics_summary,
    InvalidAlertTransition
)

from api.database_schemas import (
    TransactionResponse,
    StoredPredictionResponse,
    FraudAlertResponse,
    AlertStatusUpdate,
    AnalyticsResponse,
    AlertStatus
)


router = APIRouter(
    tags=["Database and Analytics"]
)


DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


# ==========================================
# TRANSACTION HISTORY
# ==========================================

@router.get(
    "/transactions",
    response_model=list[TransactionResponse]
)
def transaction_history(
    db: DatabaseSession,

    limit: int = Query(
        default=50,
        ge=1,
        le=100
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    return get_transactions(
        db,
        limit,
        offset
    )


@router.get(
    "/transactions/{transaction_id}",
    response_model=TransactionResponse
)
def transaction_detail(
    transaction_id: int,
    db: DatabaseSession
):

    transaction = get_transaction(
        db,
        transaction_id
    )

    if transaction is None:

        raise HTTPException(
            status_code=404,
            detail="Transaction not found"
        )

    return transaction


# ==========================================
# PREDICTION HISTORY
# ==========================================

@router.get(
    "/predictions",
    response_model=list[StoredPredictionResponse]
)
def prediction_history(
    db: DatabaseSession,

    limit: int = Query(50, ge=1, le=100),

    offset: int = Query(0, ge=0),

    is_fraud: int | None = Query(
        default=None,
        ge=0,
        le=1
    )
):

    return get_predictions(
        db,
        limit,
        offset,
        is_fraud
    )


# ==========================================
# FRAUD ALERTS
# ==========================================

@router.get(
    "/alerts",
    response_model=list[FraudAlertResponse]
)
def fraud_alerts(
    db: DatabaseSession,

    limit: int = Query(50, ge=1, le=100),

    offset: int = Query(0, ge=0),

    status: AlertStatus | None = None
):

    return get_alerts(
        db,
        limit,
        offset,
        status
    )


@router.patch(
    "/alerts/{alert_id}",
    response_model=FraudAlertResponse
)
def change_alert_status(
    alert_id: int,
    payload: AlertStatusUpdate,
    db: DatabaseSession
):

    try:

        with db.begin():

            alert = update_alert_status(
                db,
                alert_id,
                payload.status
            )

            if alert is None:

                raise HTTPException(
                    status_code=404,
                    detail="Fraud alert not found"
                )

            response = (
                FraudAlertResponse.model_validate(
                    alert
                )
            )

        return response

    except InvalidAlertTransition as exc:

        raise HTTPException(
            status_code=409,
            detail=str(exc)
        )


# ==========================================
# DASHBOARD ANALYTICS
# ==========================================

@router.get(
    "/analytics/summary",
    response_model=AnalyticsResponse
)
def analytics_summary(
    db: DatabaseSession
):

    return get_analytics_summary(db)


from database.repository import (
    get_investigation_queue,
    get_investigation_details
)

from api.database_schemas import (
    InvestigationResponse
)


InvestigationSort = Literal[
    "highest_score",
    "newest",
    "oldest",
    "highest_amount"
]


@router.get(
    "/alerts/queue",
    response_model=list[InvestigationResponse]
)
def investigation_queue(

    db: DatabaseSession,

    limit: int = Query(
        25,
        ge=1,
        le=100
    ),

    offset: int = Query(
        0,
        ge=0
    ),

    status: AlertStatus | None = None,

    sort_by: InvestigationSort = "highest_score"
):

    return get_investigation_queue(
        db=db,
        limit=limit,
        offset=offset,
        status=status,
        sort_by=sort_by
    )


@router.get(
    "/alerts/{alert_id}/details",
    response_model=InvestigationResponse
)
def investigation_details(

    alert_id: int,

    db: DatabaseSession
):

    result = get_investigation_details(
        db,
        alert_id
    )

    if result is None:

        raise HTTPException(
            status_code=404,
            detail="Fraud alert not found"
        )

    return result
