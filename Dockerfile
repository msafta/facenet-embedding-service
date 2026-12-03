# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    g++ \
    gcc \
    make \
    cmake \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir cython \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY models ./models
COPY tests ./tests
COPY pytest.ini NOTICE PREPROCESS.md VERIFY.md README.md ./

ENV EMBEDDING_MODEL_PATH=/app/models/mobilefacenet.tflite \
    EMBEDDING_MODEL_VERSION=1 \
    EMBEDDING_AUTH_TOKEN=dev-token-change-me \
    DEFAULT_ENGINE=mobilefacenet \
    INSIGHTFACE_ROOT=/app/models/buffalo_s \
    INSIGHTFACE_MODEL_VERSION=2 \
    HOST=0.0.0.0 \
    PORT=8080 \
    PYTHONUNBUFFERED=1

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -f http://127.0.0.1:8080/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
