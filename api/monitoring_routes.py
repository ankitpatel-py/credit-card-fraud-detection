import logging

from typing import Annotated

from fastapi import (
    APIRouter,
    Request,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy.orm import Session

from database.connection import get_db

from database.monitoring_repository import (
    get_monitoring_sample
)

from monitoring.config import (
    MAX_CURRENT_SAMPLE_SIZE
)

from monitoring.reference_manager import (
    ReferenceCompatibilityError
)

from monitoring.service import (
    generate_monitoring_report
)


router = APIRouter(

    prefix="/monitoring",

    tags=["Model Monitoring"]
)

logger = logging.getLogger(
    "fraud_api.monitoring"
)

DatabaseSession = Annotated[
    Session,
    Depends(get_db)
]


def get_reference_manager(request):

    manager = getattr(

        request.app.state,

        "reference_manager",

        None
    )

    if manager is None:

        raise HTTPException(

            status_code=503,

            detail="Monitoring reference unavailable"
        )

    try:

        manager.verify_model_file()

    except ReferenceCompatibilityError:

        raise HTTPException(

            status_code=409,

            detail="Monitoring model artifact mismatch"
        )

    return manager


@router.get("/health")
def monitoring_health(request: Request):

    manager = get_reference_manager(request)

    metadata = manager.get_metadata()

    return {

        "status": "healthy",

        "reference_loaded": True,

        "model_compatible": True,

        "reference_sample_size":
            metadata["sample_size"],

        "model_version":
            metadata["model_version"]
    }


@router.get("/reference")
def monitoring_reference(request: Request):

    manager = get_reference_manager(request)

    return manager.get_metadata()


@router.get("/drift")
def monitoring_drift(

    request: Request,

    db: DatabaseSession,

    sample_size: int = Query(

        default=1000,

        ge=1,

        le=MAX_CURRENT_SAMPLE_SIZE
    )
):

    manager = get_reference_manager(request)

    predictor = request.app.state.predictor

    current, sample_metadata = (
        get_monitoring_sample(

            db,

            predictor,

            sample_size
        )
    )

    if current.empty:

        raise HTTPException(

            status_code=404,

            detail="No compatible stored predictions"
        )

    # Release the read-only database transaction.

    db.rollback()

    try:

        report = generate_monitoring_report(

            manager,

            current,

            sample_metadata
        )

        return report

    except ReferenceCompatibilityError:

        raise HTTPException(

            status_code=409,

            detail="Monitoring reference mismatch"
        )

    except Exception:

        logger.error(
            "Monitoring report generation failed"
        )

        raise HTTPException(

            status_code=500,

            detail="Unable to generate monitoring report"
        )
