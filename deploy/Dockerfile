# c2c-direct — Quran verse identifier (FastConformer CTC-direct) on Cloud Run.
FROM python:3.11-slim

# System deps: libsndfile for soundfile, ffmpeg for decoding webm/m4a uploads.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    NEMO_LOG_LEVEL=ERROR \
    KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python deps first (cached layer).
COPY app/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

# App code + data + baked-in model (no network needed at runtime).
COPY app/ /app/

EXPOSE 8080
# Cloud Run sets $PORT; uvicorn binds to it.
CMD ["python", "server.py"]
