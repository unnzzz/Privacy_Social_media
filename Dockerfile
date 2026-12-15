FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake pkg-config ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel && pip install -r requirements.txt

COPY . .
RUN mkdir -p /var/data/known_faces /var/data/recordings

ENV APP_ENV=production DATA_DIR=/var/data
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:\$\{PORT:-10000\} --workers 1 --threads 4 --timeout 300 app:app"]
