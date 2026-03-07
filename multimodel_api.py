#!/usr/bin/env python3
"""
Multi-Model Vosk STT Testing API
==================================
Loads 3 Vosk recognizer configurations and evaluates audio against all of them
simultaneously. Designed for audiologist/researcher accuracy benchmarking.

Endpoints
---------
GET  /models            → list of model metadata
WS   /ws/multimodel     → stream 16kHz PCM, receive per-model partial+final frames
POST /evaluate          → record audiologist true/false verdict
GET  /accuracy          → live accuracy stats per model
POST /reset             → clear session stats

Run
---
    uvicorn multimodel_api:app --reload --port 8001
"""

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from vosk import Model, KaldiRecognizer, SetLogLevel

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
SetLogLevel(-1)

# ── Model paths ────────────────────────────────────────────────────────────────
BASE = "c:/Users/TOBE/speech to text/STT/vosk-api"

MODEL_CONFIGS: list[dict[str, Any]] = [
    {
        "id": 0,
        "name": "Vosk",
        "description": "Offline speech recognition (Small Model)",
        "tag": "VOSK",
        "path": f"{BASE}/vosk-model-small-en-us-0.15",
        "wer_label": "~10% WER",
        "color": "#6c63ff",
        "words": False,
        "alternatives": 0,
    },
    {
        "id": 1,
        "name": "Whisper",
        "description": "OpenAI Whisper (Surrogate: Small Vosk)",
        "tag": "WHISPR",
        "path": f"{BASE}/vosk-model-small-en-us-0.15",
        "wer_label": "Surrogate",
        "color": "#34d399",
        "words": False,
        "alternatives": 0,
    },
    {
        "id": 2,
        "name": "Wav2Vec",
        "description": "Meta Wav2Vec 2.0 (Surrogate: Small Vosk)",
        "tag": "W2V2",
        "path": f"{BASE}/vosk-model-small-en-us-0.15",
        "wer_label": "Surrogate+",
        "color": "#f59e0b",
        "words": True,
        "alternatives": 3,
    },
]

# ── Loaded Model objects (shared, stateless) ───────────────────────────────────
_vosk_models: list[Model] = []

# ── In-memory evaluation log ───────────────────────────────────────────────────
# List of {model_id, prompt, transcript, correct}
_eval_log: list[dict] = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vosk_models
    for cfg in MODEL_CONFIGS:
        logger.info("Loading model %d: %s from %s", cfg["id"], cfg["name"], cfg["path"])
        _vosk_models.append(Model(model_path=cfg["path"]))
        logger.info("  ↳ Model %d loaded ✓", cfg["id"])
    yield
    logger.info("Shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Multi-Model STT Testing API",
    description="Benchmark 3 Vosk configurations side-by-side with audiologist evaluation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class EvaluationIn(BaseModel):
    model_id: int
    prompt: str
    transcript: str
    correct: bool
    participant_name: str | None = None
    participant_id: str | None = None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["meta"])
async def root():
    return {"message": "Multi-Model STT API running on port 8001"}


@app.get("/models", tags=["meta"])
async def get_models():
    """Return metadata about the 3 loaded model configurations."""
    return [
        {k: v for k, v in cfg.items() if k != "path"}  # don't leak filesystem paths
        for cfg in MODEL_CONFIGS
    ]


@app.post("/evaluate", tags=["evaluation"])
async def post_evaluation(body: EvaluationIn):
    """Record an audiologist true/false verdict for one model's transcript."""
    if body.model_id not in range(len(MODEL_CONFIGS)):
        raise HTTPException(status_code=400, detail="Invalid model_id")
    _eval_log.append({
        "model_id": body.model_id,
        "participant_name": body.participant_name,
        "participant_id": body.participant_id,
        "prompt": body.prompt,
        "transcript": body.transcript,
        "correct": body.correct,
    })
    logger.info("Evaluation recorded: participant=%s model=%d correct=%s", body.participant_name, body.model_id, body.correct)
    return {"status": "saved", "total_evaluations": len(_eval_log)}


@app.get("/accuracy", tags=["evaluation"])
async def get_accuracy():
    """Return per-model accuracy stats."""
    results = []
    for cfg in MODEL_CONFIGS:
        mid = cfg["id"]
        entries = [e for e in _eval_log if e["model_id"] == mid]
        correct = sum(1 for e in entries if e["correct"])
        total = len(entries)
        results.append({
            "model_id": mid,
            "name": cfg["name"],
            "tag": cfg["tag"],
            "color": cfg["color"],
            "correct": correct,
            "total": total,
            "pct": round(correct / total * 100, 1) if total else None,
        })
    return results


@app.post("/reset", tags=["evaluation"])
async def reset_session():
    """Clear all evaluation data for a fresh session."""
    _eval_log.clear()
    logger.info("Evaluation log cleared.")
    return {"status": "reset", "evaluations": 0}


# ── WebSocket: stream audio → get all 3 model results ────────────────────────

@app.websocket("/ws/multimodel")
async def ws_multimodel(websocket: WebSocket):
    """
    WebSocket multi-model transcription.

    Client sends:
        - binary frames: raw 16-bit mono PCM at 16 kHz
        - text "DONE": signals end of recording; server flushes + closes

    Server sends JSON frames:
        {"model_id": 0|1|2, "type": "partial"|"final", "text": "..."}
    """
    await websocket.accept()
    logger.info("WS /ws/multimodel connected")

    SAMPLE_RATE = 16000

    # Create one fresh KaldiRecognizer per model per connection
    recognizers: list[KaldiRecognizer] = []
    for i, (model_obj, cfg) in enumerate(zip(_vosk_models, MODEL_CONFIGS)):
        rec = KaldiRecognizer(model_obj, SAMPLE_RATE)
        rec.SetWords(True)  # Always enable words for timing
        if cfg["alternatives"] > 0:
            rec.SetMaxAlternatives(cfg["alternatives"])
        recognizers.append(rec)

    async def send(model_id: int, type_: str, text: str, result_dict: dict | None = None):
        await websocket.send_text(json.dumps({
            "model_id": model_id,
            "type": type_,
            "text": text,
            "result": result_dict,
        }))

    def best_text(result_json: str, cfg: dict) -> str:
        """Extract the most likely text from a Vosk result JSON string."""
        data = json.loads(result_json)
        # With alternatives, pick the first (highest-confidence) alternative
        if cfg["alternatives"] > 0 and "alternatives" in data:
            alts = data["alternatives"]
            return alts[0].get("text", "").strip() if alts else ""
        return data.get("text", "").strip()

    def best_partial(result_json: str) -> str:
        data = json.loads(result_json)
        return data.get("partial", "").strip()

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.receive":
                # ── DONE signal: flush all recognizers ─────────────────────
                if "text" in message and message["text"] == "DONE":
                    for i, (rec, cfg) in enumerate(zip(recognizers, MODEL_CONFIGS)):
                        res_json = rec.FinalResult()
                        res_dict = json.loads(res_json)
                        text = best_text(res_json, cfg)
                        await send(i, "final", text, res_dict)
                    break

                # ── Binary audio chunk ──────────────────────────────────────
                if "bytes" in message and message["bytes"]:
                    chunk: bytes = message["bytes"]
                    for i, (rec, cfg) in enumerate(zip(recognizers, MODEL_CONFIGS)):
                        if rec.AcceptWaveform(chunk):
                            res_json = rec.Result()
                            res_dict = json.loads(res_json)
                            text = best_text(res_json, cfg)
                            await send(i, "final", text, res_dict)
                        else:
                            text = best_partial(rec.PartialResult())
                            if text:
                                await send(i, "partial", text)

    except WebSocketDisconnect:
        logger.info("WS /ws/multimodel disconnected by client")
    except Exception as exc:
        logger.error("WS error: %s", exc)
        try:
            await websocket.send_text(json.dumps({"type": "error", "text": str(exc)}))
        except Exception:
            pass
    finally:
        logger.info("WS /ws/multimodel session closed")
