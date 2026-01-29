# SpeechBrain Conformer Streaming ASR

Real-time speech-to-text service using SpeechBrain's Conformer model with WebSocket streaming.

## Setup

Download `model.ckpt`, `normalizer.ckpt`, and `tokenizer.ckpt` from [here](https://huggingface.co/speechbrain/asr-streaming-conformer-librispeech/tree/main).

Then build the Docker image, or you can directly use this pre-built Docker image: `codeninja04/speechbrain_conformer_streaming_asr:latest`

## Docker Image

**Docker Hub:** `codeninja04/speechbrain_conformer_streaming_asr:latest`

## Quick Start

```bash
# Pull and run
docker pull codeninja04/speechbrain_conformer_streaming_asr:latest
docker run -d -p 8000:8000 --name speechbrain-asr codeninja04/speechbrain_conformer_streaming_asr:latest

# Or use Docker Compose
docker compose up -d
```

Service available at `http://localhost:8000`

## API Endpoints

- **Health Check:** `GET /`
- **WebSocket Streaming:** `WS /ws/listen`

## Load Testing

Run load tests to benchmark the service:

```bash
python load_test.py
```

## Building from Source

```bash
docker build -t speechbrain_conformer_streaming_asr:latest .
```
