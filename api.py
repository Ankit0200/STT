#!/usr/bin/env python3
"""
FastAPI wrapper around Vosk speech-to-text.

Endpoints
---------
POST /transcribe
    Upload a WAV file (mono 16-bit PCM) → returns full transcript as JSON.

WebSocket /ws/transcribe
    Stream raw PCM bytes (16-bit, mono, 16 kHz) from the browser mic.
    Server sends back JSON frames:
        {"type": "partial", "text": "..."} — in-progress phrase
        {"type": "final",   "text": "..."} — completed phrase
    Client sends "DONE" (text) when recording stops; server flushes and closes.

Usage
-----
    uvicorn api:app --reload --port 8000
"""

import io
import json
import wave
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from vosk import Model, KaldiRecognizer, SetLogLevel

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
SetLogLevel(-1)  # suppress Vosk internal logs

# ── Model – loaded once at startup ────────────────────────────────────────────
MODEL_PATH = "/Users/ankitdevkota/Desktop/Research_zhou/vosk/vosk-api/bigger-vosk"
_model: Model | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    logger.info("Loading Vosk model from %s …", MODEL_PATH)
    _model = Model(model_path=MODEL_PATH)
    logger.info("Vosk model loaded ✓")
    yield
    logger.info("Shutting down.")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Vosk Speech-to-Text API",
    description="FastAPI wrapper around the Vosk offline speech recognition engine.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _transcribe_wav_bytes(data: bytes) -> dict:
    """Transcribe raw WAV file bytes and return a result dict."""
    try:
        wf = wave.open(io.BytesIO(data), "rb")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Cannot open file as WAV: {exc}")

    channels   = wf.getnchannels()
    sampwidth  = wf.getsampwidth()
    comptype   = wf.getcomptype()
    framerate  = wf.getframerate()
    duration   = wf.getnframes() / framerate

    if channels != 1 or sampwidth != 2 or comptype != "NONE":
        raise HTTPException(
            status_code=422,
            detail=(
                f"Audio must be mono (1 channel), 16-bit PCM, uncompressed WAV. "
                f"Got: channels={channels}, sampwidth={sampwidth*8}bit, compression={comptype}"
            ),
        )

    rec = KaldiRecognizer(_model, framerate)
    rec.SetWords(True)

    transcript_parts: list[str] = []
    chunk_size = 4000

    while True:
        chunk = wf.readframes(chunk_size)
        if not chunk:
            break
        if rec.AcceptWaveform(chunk):
            result = json.loads(rec.Result())
            text = result.get("text", "").strip()
            if text:
                transcript_parts.append(text)

    final = json.loads(rec.FinalResult())
    final_text = final.get("text", "").strip()
    if final_text:
        transcript_parts.append(final_text)

    return {
        "transcript": " ".join(transcript_parts) if transcript_parts else "",
        "parts": transcript_parts,
        "audio_info": {
            "channels": channels,
            "sample_rate": framerate,
            "duration_seconds": round(duration, 2),
        },
    }

# ── Routes ──────────────────────────────────────────────────────────────────


@app.get("/", tags=["meta"])
async def root():
    return {"message": "Vosk STT API is running. POST /transcribe or WS /ws/transcribe"}


@app.post("/transcribe", tags=["STT"])
async def transcribe_file(file: UploadFile = File(...)):
    """
    Upload a WAV file (mono 16-bit PCM) and receive the full transcript.
    """
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are accepted.")

    raw = await file.read()
    logger.info("Received file '%s' (%d bytes)", file.filename, len(raw))

    result = _transcribe_wav_bytes(raw)
    logger.info("Transcript: %s", result["transcript"][:120])
    return JSONResponse(content=result)


@app.websocket("/ws/transcribe")
async def ws_transcribe(websocket: WebSocket):
    """
    WebSocket endpoint for real-time microphone transcription.

    Protocol:
        Client sends binary frames of raw 16-bit mono PCM at 16 kHz.
        Server sends JSON: {"type": "partial"|"final", "text": "..."}
        Client sends text "DONE" to signal end; server sends final result and closes.
    """
    await websocket.accept()
    logger.info("WebSocket connection established")

    SAMPLE_RATE = 16000
    rec = KaldiRecognizer(_model, SAMPLE_RATE)
    rec.SetWords(True)

    try:
        while True:
            message = await websocket.receive()

            # Control message: client is done recording
            if message.get("type") == "websocket.receive":
                if "text" in message and message["text"] == "DONE":
                    final = json.loads(rec.FinalResult())
                    text = final.get("text", "").strip()
                    await websocket.send_text(json.dumps({"type": "final", "text": text}))
                    break

                # Binary audio chunk
                if "bytes" in message and message["bytes"]:
                    chunk: bytes = message["bytes"]
                    if rec.AcceptWaveform(chunk):
                        result = json.loads(rec.Result())
                        text = result.get("text", "").strip()
                        await websocket.send_text(json.dumps({"type": "final", "text": text}))
                    else:
                        partial = json.loads(rec.PartialResult())
                        text = partial.get("partial", "").strip()
                        if text:
                            await websocket.send_text(json.dumps({"type": "partial", "text": text}))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected by client")
    except Exception as exc:
        logger.error("WebSocket error: %s", exc)
        try:
            await websocket.send_text(json.dumps({"type": "error", "text": str(exc)}))
        except Exception:
            pass
    finally:
        logger.info("WebSocket session closed")
