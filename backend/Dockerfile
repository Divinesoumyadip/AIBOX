FROM python:3.11-slim

WORKDIR /app

# System dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxrender1 libxext6 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy ML code (build context = project root)
COPY ml /app/ml

# Copy pre-trained model artifacts (committed to repo, no volume shadow)
COPY artifacts /app/artifacts

# Copy backend code
COPY backend /app/backend

# Create runtime directories
RUN mkdir -p /app/heatmaps /app/data

WORKDIR /app/backend

ENV PYTHONUNBUFFERED=1
ENV ARTIFACTS_DIR=/app/artifacts
ENV HEATMAPS_DIR=/app/heatmaps
ENV DATABASE_URL=sqlite:////app/data/image_quality.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
