import time
import uuid

from fastapi import Request
from fastapi.responses import JSONResponse

from src.logger import logger


async def request_logging_middleware(
    request: Request,
    call_next
):

    request_id = str(uuid.uuid4())

    request.state.request_id = request_id

    start_time = time.perf_counter()

    try:

        response = await call_next(request)

    except Exception as exc:

        logger.error(
            "request_id=%s unexpected_error=%s",
            request_id,
            type(exc).__name__
        )

        response = JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "request_id": request_id
            }
        )

    duration = (
        time.perf_counter() - start_time
    ) * 1000

    route = request.scope.get("route")

    endpoint = getattr(
        route,
        "path",
        "unknown"
    )

    status_code = response.status_code

    if status_code >= 500:
        level = "error"

    elif status_code >= 400:
        level = "warning"

    else:
        level = "info"

    log_method = getattr(logger, level)

    log_method(
        "request_id=%s method=%s endpoint=%s "
        "status=%s latency_ms=%.2f",
        request_id,
        request.method,
        endpoint,
        status_code,
        duration
    )

    response.headers["X-Request-ID"] = request_id

    response.headers["X-Process-Time-Ms"] = (
        f"{duration:.2f}"
    )

    return response
