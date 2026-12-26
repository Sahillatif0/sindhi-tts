"""Local OpenAI-compatible FastAPI TTS server for Perso-Arabic Sindhi.

Endpoints:
  GET  /health           -> model, device providers, available voices
  GET  /v1/voices        -> list available Sindhi voicepacks
  POST /v1/phonemize     -> normalize & convert Perso-Arabic Sindhi to StyleTTS2 IPA
  POST /v1/audio/speech  -> OpenAI TTS-compatible endpoint returning 24 kHz WAV or PCM

Run locally (GPU or CPU-only):
    SINDHI_TTS_MODEL_DIR=./models/sindhi-styletts2-onnx uvicorn sindhi_tts.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import os
import time
import wave
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from sindhi_tts import __version__
from sindhi_tts.inference import SindhiTTSOnnx
from sindhi_tts.text import SindhiG2P, normalize_sindhi_text


class SpeechRequest(BaseModel):
    model: str = Field(default="sindhi-styletts2", description="Model identifier")
    input: str = Field(..., min_length=1, max_length=5000, description="Perso-Arabic Sindhi text")
    voice: str | None = Field(default=None, description="Voice name (e.g., sindhi_female, sindhi_male)")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech speed multiplier")
    response_format: Literal["wav", "pcm"] = Field(default="wav", description="Audio format")


class PhonemizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


def _float32_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm16 = np.clip(audio, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _float32_to_pcm_bytes(audio: np.ndarray) -> bytes:
    pcm16 = np.clip(audio, -1.0, 1.0)
    return (pcm16 * 32767.0).astype("<i2").tobytes()


def create_app(
    model_dir: str | Path | None = None,
    device: str | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Sindhi TTS (Perso-Arabic StyleTTS2 ONNX)",
        version=__version__,
        description="Local GPU & CPU-only Perso-Arabic Sindhi Text-to-Speech API",
    )

    resolved_dir = model_dir or os.environ.get("SINDHI_TTS_MODEL_DIR")
    resolved_dev = device or os.environ.get("SINDHI_TTS_DEVICE", "auto")

    engine_holder: dict[str, SindhiTTSOnnx | None] = {"engine": None}
    g2p_fallback = SindhiG2P()

    def _get_engine() -> SindhiTTSOnnx:
        if engine_holder["engine"] is None:
            if not resolved_dir:
                raise HTTPException(
                    status_code=503,
                    detail="SINDHI_TTS_MODEL_DIR is not configured. Point it to the exported ONNX bundle.",
                )
            try:
                engine_holder["engine"] = SindhiTTSOnnx(resolved_dir, device=resolved_dev)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Failed to load ONNX model: {exc}") from exc
        return engine_holder["engine"]

    @app.get("/health")
    def health() -> dict[str, object]:
        eng = engine_holder["engine"]
        return {
            "status": "ok",
            "version": __version__,
            "model_dir": str(resolved_dir) if resolved_dir else None,
            "loaded": eng is not None,
            "providers": eng.providers if eng else None,
            "voices": eng.available_voices() if eng else [],
        }

    @app.get("/v1/voices")
    def list_voices() -> dict[str, object]:
        eng = _get_engine()
        return {
            "voices": eng.available_voices(),
            "default": eng.default_voice,
            "sample_rate": eng.sample_rate,
        }

    @app.post("/v1/phonemize")
    def phonemize(req: PhonemizeRequest) -> dict[str, str]:
        eng = engine_holder["engine"]
        g2p = eng.g2p if eng is not None else g2p_fallback
        norm = normalize_sindhi_text(req.text)
        ipa = g2p.phonemize(norm, normalize=False)
        return {"normalized": norm, "ipa": ipa}

    @app.post("/v1/audio/speech")
    def create_speech(req: SpeechRequest) -> Response:
        eng = _get_engine()
        t0 = time.perf_counter()
        try:
            audio, sr = eng.synthesize(req.input, voice=req.voice, speed=req.speed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dur_s = len(audio) / float(sr) if len(audio) else 0.0

        if req.response_format == "pcm":
            payload = _float32_to_pcm_bytes(audio)
            media_type = "audio/pcm"
        else:
            payload = _float32_to_wav_bytes(audio, sr)
            media_type = "audio/wav"

        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "X-Sample-Rate": str(sr),
                "X-Audio-Duration-Sec": f"{dur_s:.3f}",
                "X-Inference-Ms": f"{elapsed_ms:.1f}",
                "X-Execution-Providers": ",".join(eng.providers),
            },
        )

    return app


app = create_app()
