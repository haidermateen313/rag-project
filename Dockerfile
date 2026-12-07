FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY .env.example ./.env.example
COPY README.md ./README.md

# Persistent data directory for SQLite and uploads
RUN mkdir -p /app/data/uploads /app/data/faiss

EXPOSE 8000

# Keep --workers 1 so in-process SQLite rate limiting and state stay consistent
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
