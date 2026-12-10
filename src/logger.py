import logging

from logging.handlers import RotatingFileHandler
from src.config import LOG_DIR


def setup_logger():

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    logger = logging.getLogger("fraud_api")

    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Prevent duplicate handlers
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    # Terminal logging
    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    # File logging
    file_handler = RotatingFileHandler(
        LOG_DIR / "fraud_api.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = setup_logger()
