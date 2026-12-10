from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from starlette.exceptions import HTTPException

from src.logger import logger
from src.config import INPUT_FEATURES


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):

    request_id = getattr(
        request.state,
        "request_id",
        None
    )

    errors = []

    for error in exc.errors():

        # Preserve known field names and batch positions
        location = [
            part for part in error["loc"]
            if isinstance(part, int)
            or part in INPUT_FEATURES
            or part in (
                "body",
                "transactions",
                "query",
                "path",
                "is_fraud",
                "limit",
                "offset",
                "status",
                "transaction_id",
                "alert_id"
            )
        ]

        errors.append({
            "field": ".".join(map(str, location)),
            "type": error["type"]
        })

    logger.warning(
        "request_id=%s validation_errors=%s",
        request_id,
        len(errors)
    )

    return JSONResponse(
        status_code=422,
        content={
            "error": "Transaction validation failed",
            "request_id": request_id,
            "details": errors
        }
    )


async def http_exception_handler(
    request: Request,
    exc: HTTPException
):

    request_id = getattr(
        request.state,
        "request_id",
        None
    )

    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": exc.detail,
            "request_id": request_id
        }
    )
