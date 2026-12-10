FROM fraud-dashboard-runtime:1.0.0

USER root

WORKDIR /app

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    API_BASE_URL=http://fraud-api-test:8001

# Dashboard application

COPY --chown=appuser:appuser \
    dashboard/ /app/dashboard/

# Shared configuration and validation schema

COPY --chown=appuser:appuser \
    src/config.py /app/src/config.py

COPY --chown=appuser:appuser \
    api/schemas.py /app/api/schemas.py

# Preserve the Streamlit theme configuration

COPY --chown=appuser:appuser \
    .streamlit/config.toml /app/.streamlit/config.toml

RUN touch /app/src/__init__.py \
          /app/api/__init__.py \
    && mkdir -p /app/reports /app/data /app/models /app/logs \
    && chown -R appuser:appuser \
        /app/src \
        /app/api \
        /app/reports \
        /app/data \
        /app/models \
        /app/logs

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5).close()" || exit 1

CMD ["python", "-m", "streamlit", "run", \
     "dashboard/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
