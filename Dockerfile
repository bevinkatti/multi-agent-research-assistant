# ============================================================
# Stage 1: Build Next.js 14 static export (frontend/out)
# ============================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend

COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# ============================================================
# Stage 2: Python 3.11 FastAPI + ChromaDB + Pre-warmed Embeddings
# ============================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False \
    CHROMA_ANONYMIZED_TELEMETRY=False \
    HOME=/home/user

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 required by Hugging Face Spaces
RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Pre-download all-MiniLM-L6-v2 into HF_HOME during build for zero cold-start latency
RUN mkdir -p /app/.cache/huggingface && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .
COPY --from=frontend-builder /frontend/out /app/frontend/out

RUN mkdir -p /tmp/chroma /app/eval && \
    chown -R user:user /app && \
    chmod -R a+rX /app/.cache/huggingface && \
    chmod -R 777 /tmp

USER user

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
