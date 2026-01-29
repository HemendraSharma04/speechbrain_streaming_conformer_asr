FROM python:3.10-slim

# Install system dependencies
# build-essential: needed for compiling Python packages with C extensions
# libsndfile1: required by soundfile/librosa (used by speechbrain)
# sox: required by soxr (used by librosa)
# ffmpeg: NOT needed - audio comes as raw bytes via WebSocket, no file I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    sox \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install Python dependencies
# Using pip instead of uv to ensure all transitive dependencies are installed correctly
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY hyperparams.yaml .
COPY tokenizer.ckpt .
COPY model.ckpt .
COPY normalizer.ckpt .
COPY tokenizer.ckpt .
# COPY templates ./templates

EXPOSE 8000
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "5"]