FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements/constraints.txt /tmp/requirements/
COPY requirements/dashboard.txt /tmp/requirements/

RUN python -m pip install \
        --no-cache-dir \
        --only-binary=:all: \
        -r /tmp/requirements/dashboard.txt \
    && python -m pip check

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 \
        --gid 10001 \
        --create-home appuser \
    && chown appuser:appuser /app

USER appuser

CMD ["python", "--version"]
