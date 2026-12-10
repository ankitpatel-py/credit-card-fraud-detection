import logging

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Request
)

from sqlalchemy.orm import Session

from database.connection import get_db

from database.global_shap_repository import (
    get_explanation_sample
)

from api.schemas import TransactionInput

from src.global_explainer import (
    GlobalFraudExplainer
)


router = APIRouter(
    prefix="/analytics",
    tags=["Global Model Explainability"]
)

logger = logging.getLogger(
    "fraud_api.global_shap"
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


@router.get("/global-shap")
def global_shap(

    request: Request,

    db: DatabaseSession,

    sample_size: int = Query(
        default=100,
        ge=1,
        le=200
    )
):

    predictor = request.app.state.predictor

    transactions, scores, labels = (
        get_explanation_sample(
            db,
            predictor,
            sample_size
        )
    )

    if not transactions:

        raise HTTPException(

            status_code=404,

            detail="No compatible predictions available"
        )

    # Release the database transaction
    # before performing model computation.

    db.rollback()

    try:

        validated = [

            TransactionInput
            .model_validate(transaction)
            .model_dump()

            for transaction in transactions
        ]

        with request.app.state.prediction_lock:

            explainer = GlobalFraudExplainer(
                request.app.state.explainer
            )

            result = explainer.explain_batch(

                validated,

                scores,

                labels
            )

        result["requested_sample_size"] = sample_size

        result["sampling_method"] = (
            "latest_compatible_predictions"
        )

        return result

    except Exception:

        logger.error(
            "Global SHAP computation failed"
        )

        raise HTTPException(

            status_code=500,

            detail="Unable to compute global SHAP"
        )
