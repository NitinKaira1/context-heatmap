FROM python:3.11-slim

WORKDIR /app

# System deps: pymupdf needs a few build/runtime libs on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Files uploaded at runtime live here (ephemeral unless you mount a volume)
RUN mkdir -p /app/uploads

ENV PYTHONUNBUFFERED=1
WORKDIR /app/backend

EXPOSE 8000

# --workers 1 is required: chunk/embedding state lives in process memory,
# so a single worker keeps everything consistent. Scale via a bigger machine,
# not more workers, unless rag_engine is moved to shared storage (see README).
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
