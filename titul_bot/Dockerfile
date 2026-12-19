# Phase 5 — Production Dockerfile for Titul Varaq
# Python 3.13-slim + minimal OpenCV runtime libs
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEV_MODE=false \
    OCR_MODE=mock

# Install minimal OpenCV runtime dependencies + curl for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (for better layer caching)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir greenlet>=3.0.0

# Copy application code
COPY . /app

# Create data/upload directories
RUN mkdir -p /app/data /app/uploads /app/exports

EXPOSE 8000

# Run the FastAPI API by default; the bot service overrides this via docker-compose
CMD ["python", "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
