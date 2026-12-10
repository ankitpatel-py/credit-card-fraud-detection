FROM fraud-mlflow-runtime:1.0.0

USER root

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN mkdir -p /mlflow/db /mlflow/artifacts \
    && chown -R 10001:10001 /mlflow

USER 10001:10001

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s \
    --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=5).read()"

CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:////mlflow/db/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--serve-artifacts", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--workers", "1", \
     "--allowed-hosts", "localhost:*,127.0.0.1:*,fraud-mlflow-persistent:*"]
