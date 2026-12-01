# syntax=docker/dockerfile:1

# ---------- stage 1: build wheel ของ insightface (ต้อง compile)
FROM python:3.12-slim AS builder
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel cython "numpy<2" \
    && pip wheel --no-cache-dir --no-build-isolation --wheel-dir /wheels -r requirements.txt

# ---------- stage 2: runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_GPU=0
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/* && rm -rf /wheels

# โหลด model buffalo_l (~300MB) ไว้ใน image เลย ตอนรันจะได้ไม่ต้องโหลดใหม่
RUN python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])"

COPY app ./app
COPY static ./static
RUN mkdir -p data models certs

EXPOSE 8000
# มี cert.pem/key.pem ใน /app/certs -> รันแบบ https, ไม่มี -> http
# workers ต้องเป็น 1 เพราะ challenge เก็บใน memory
CMD ["sh", "-c", "if [ -f \"$SSL_CERTFILE\" ] && [ -f \"$SSL_KEYFILE\" ]; then echo 'starting with HTTPS'; exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1 --ssl-certfile \"$SSL_CERTFILE\" --ssl-keyfile \"$SSL_KEYFILE\"; else echo 'starting with HTTP'; exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1; fi"]
