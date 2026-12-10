FROM fraud-api-runtime:1.0.0

USER root

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

COPY --chown=appuser:appuser src/ /app/src/
COPY --chown=appuser:appuser api/ /app/api/
COPY --chown=appuser:appuser database/ /app/database/
COPY --chown=appuser:appuser monitoring/ /app/monitoring/

RUN mkdir -p \
        /app/models \
        /app/data/monitoring \
        /app/reports \
        /app/logs \
    && chown -R appuser:appuser \
        /app/models \
        /app/data \
        /app/reports \
        /app/logs

USER appuser

EXPOSE 8001

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=5).close()" || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8001", \
     "--workers", "1", \
     "--no-access-log"]
