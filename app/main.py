"""FastAPI app — the two ways audio reaches the model.

POST /analyze  — one-shot upload: decode -> quality gate -> predict -> JSON
WebSocket /stream — live mic audio: PCM chunks in, predictions out as they arrive

Both share the same pipeline (app/audio.py) and predictor (app/inference.py).
Privacy: uploaded bytes live only for the request — nothing is persisted.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
import numpy as np
 
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.audio import (
    AudioDecodeError,
    assess_quality,
    load_audio,
    normalize_level,
    trim_silence,
)
from app.inference import build_predictor, SAMPLE_RATE
from app.models import AnalyzeResponse, Attribute

# Logging: enable via LOG_REQUESTS=true environment variable
LOG_REQUESTS = os.getenv("LOG_REQUESTS", "").lower() in ("1", "true", "yes")
if LOG_REQUESTS:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger = logging.getLogger(__name__)
else:
    logger = logging.getLogger(__name__)
    logger.addHandler(logging.NullHandler())
 
 
app = FastAPI(title="Caller Attribute Inference")
predictor = build_predictor()

# Warmup: run one inference on silence at startup so torch kernels and
# memory pools are initialized before the first real request arrives.
# Without this the first Analyze/stream call pays a ~1-3 s cold-start cost.
predictor.predict(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
 
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB cap — matches the UI's stated limit
 
 
@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}
 
 
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    audio: UploadFile = File(...),
    mock_language: str | None = Form(default=None),
) -> AnalyzeResponse:
    t0 = time.perf_counter()
    raw = await audio.read(MAX_UPLOAD_BYTES + 1)  # +1 byte detects oversized uploads

    # Contract defaults: every attribute starts as "unknown". Only the
    # attribute we implement (language) ever gets populated below.
    attrs = {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }
    quality = "insufficient"

    if raw and len(raw) <= MAX_UPLOAD_BYTES:
        try:
            # Same pipeline as streaming: decode -> trim -> quality gate.
            # Inference only runs on audio the gate calls usable — bad
            # audio returns "unknown" instead of a confident wrong guess.
            wave, sr = load_audio(raw)
            wave = trim_silence(wave, sr)
            quality = assess_quality(wave, sr)
            if quality != "insufficient":
                # to_thread keeps the ~50ms model call off the event loop
                attrs = await asyncio.to_thread(
                    predictor.predict,
                    normalize_level(wave, sr),
                    sr,
                    scenario=mock_language,
                )
        except AudioDecodeError:
            quality = "insufficient"  # undecodable upload -> honest "insufficient"
 
    response = AnalyzeResponse(
        contact_id=str(uuid.uuid4()),
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=int((time.perf_counter() - t0) * 1000),
        audio_quality=quality,
    )

    if LOG_REQUESTS:
        logger.info(
            "contact_id=%s language=%s confidence=%.3f quality=%s processing_ms=%d",
            response.contact_id,
            response.language.prediction,
            response.language.confidence,
            response.audio_quality,
            response.processing_ms,
        )

    return response

@app.websocket("/stream")
async def stream_audio(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established")

    # 6 s ring buffer of recent PCM; we always infer on the last 5 s of it.
    # Buffer > window so wrap-around never loses the inference slice.
    buffer = np.zeros(6 * SAMPLE_RATE, dtype=np.float32)
    write_idx = 0
    inference_seconds = 5.0
    inference_samples = int(inference_seconds * SAMPLE_RATE)

    try:
        while True:
            try:
                message = await websocket.receive()
            except Exception as e:
                # Break on any receive error (including disconnect)
                if "disconnect" in str(e).lower():
                    logger.info("WebSocket disconnected during receive")
                else:
                    logger.error(f"WebSocket receive error: {e}")
                break

            # Handle "rendered" messages from frontend (log displayed languages distinctly)
            if "text" in message and message["type"] == "text":
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if isinstance(data, dict) and data.get("type") == "rendered":
                    if LOG_REQUESTS:
                        logger.info(
                            "*** UI DISPLAYED *** language=%s confidence=%.3f",
                            data.get("language"),
                            data.get("confidence"),
                        )
                continue

            # Handle audio chunks
            chunk = message.get("bytes")
            if chunk is None:
                continue

            # Convert bytes to float32 array
            samples = np.frombuffer(chunk, dtype=np.float32)

            # Add to circular buffer
            chunk_len = len(samples)
            if write_idx + chunk_len <= len(buffer):
                buffer[write_idx:write_idx + chunk_len] = samples
                write_idx += chunk_len
            else:
                # Wrap around
                remaining = len(buffer) - write_idx
                buffer[write_idx:] = samples[:remaining]
                buffer[:chunk_len - remaining] = samples[remaining:]
                write_idx = chunk_len - remaining

            # Calculate total samples in buffer
            total_samples = min(write_idx, len(buffer))
            if write_idx >= len(buffer):
                total_samples = len(buffer)

            # Run inference when we have enough audio
            if total_samples >= inference_samples:
                try:
                    # Get last inference_samples from buffer
                    if write_idx >= inference_samples:
                        wave = buffer[write_idx - inference_samples:write_idx]
                    else:
                        # Wrap-around case
                        wave = np.concatenate([
                            buffer[len(buffer) - (inference_samples - write_idx):],
                            buffer[:write_idx]
                        ])

                    wave = trim_silence(wave, SAMPLE_RATE)
                    quality = assess_quality(wave, SAMPLE_RATE)

                    if quality != "insufficient":
                        infer_start = time.perf_counter()
                        attrs = await asyncio.to_thread(
                            predictor.predict,
                            normalize_level(wave, SAMPLE_RATE),
                            SAMPLE_RATE,
                        )
                        inference_ms = (time.perf_counter() - infer_start) * 1000
                        lang = attrs["language"]
                        # Only send if websocket is still open
                        if websocket.client_state.name == "CONNECTED":
                            await websocket.send_json({
                                "language": {
                                    "prediction": lang.prediction,
                                    "confidence": lang.confidence,
                                },
                                "audio_quality": quality,
                                "inference_ms": round(inference_ms),
                            })
                            if LOG_REQUESTS:
                                logger.info(
                                    "WebSocket: language=%s confidence=%.3f quality=%s inference_ms=%.0f",
                                    lang.prediction,
                                    lang.confidence,
                                    quality,
                                    inference_ms,
                                )
                except Exception as e:
                    # Silently ignore send errors after disconnect
                    if "send" not in str(e).lower() and "disconnect" not in str(e).lower():
                        logger.error(f"Inference error: {e}")

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")