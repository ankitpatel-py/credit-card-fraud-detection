from api.monitoring_routes import router as monitoring_router
from monitoring.reference_manager import ReferenceManager
import logging
from api.explanation_routes import router as explanation_router
from src.explainer import FraudExplainer
from api.database_routes import router as database_router
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from src.predictor import FraudPredictor
from src.logger import logger

from api.routes import router

from api.middleware import request_logging_middleware

from api.exceptions import (
    validation_exception_handler,
    http_exception_handler
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting fraud detection API")

    try:

        app.state.predictor = FraudPredictor()

        app.state.reference_manager = None
        try:
            app.state.reference_manager = ReferenceManager(
                app.state.predictor
            )
        except Exception as exc:
            logging.getLogger('fraud_api').warning(
                'Monitoring reference unavailable: %s',
                type(exc).__name__
            )
        app.state.explainer = FraudExplainer(app.state.predictor)
        app.state.prediction_lock = Lock()

        logger.info(
            "Model loaded: %s",
            app.state.predictor.model_name
        )

        logger.info(
            "Model threshold: %s",
            app.state.predictor.threshold
        )

    except Exception as exc:

        logger.critical(
            "Model initialization failed: %s",
            type(exc).__name__
        )

        raise

    try:
        yield

    finally:

        app.state.predictor = None

        logger.info("Fraud detection API stopped")


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Fraud detection powered by LightGBM "
        "with cost-sensitive threshold optimization."
    ),
    version="1.0.0"
)

app.router.lifespan_context = lifespan


# Register request middleware
app.middleware("http")(
    request_logging_middleware
)


# Register custom exception handlers
app.add_exception_handler(
    RequestValidationError,
    validation_exception_handler
)

app.add_exception_handler(
    HTTPException,
    http_exception_handler
)


# Register API endpoints
app.include_router(router)

app.include_router(database_router)

app.include_router(explanation_router)



from api.analytics_routes import router as analytics_router

app.include_router(analytics_router)


from api.global_shap_routes import router as global_shap_router

app.include_router(global_shap_router)

app.include_router(monitoring_router)
