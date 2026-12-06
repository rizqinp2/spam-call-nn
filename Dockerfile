# syntax=docker/dockerfile:1

# Runtime image untuk Spam Call Scoring API.
#
# Sengaja dijalankan dengan satu worker: rate limit disimpan di memori proses,
# jadi beberapa worker akan punya kuota terpisah. Pindahkan kuota ke Redis lebih
# dulu bila ingin menaikkan jumlah worker.
#
# Image TIDAK membawa model. Direktori artifacts/ di-mount saat runtime
# (lihat docker-compose.yml) karena artefak dihasilkan oleh proses pelatihan.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    SPAM_CALL_ARTIFACTS=/app/artifacts

# libgomp1 dibutuhkan TensorFlow dan scipy pada image slim.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependensi dipisah dari kode agar layer cache tetap terpakai.
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY spam_call_nn ./spam_call_nn

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "spam_call_nn.api:app", "--host", "0.0.0.0", "--port", "8000"]
