"""Tests for FastAPI OpenAI-compatible TTS server and WAV/PCM encoders."""

import io
import wave

import numpy as np
import pytest

from sindhi_tts.server import _float32_to_pcm_bytes, _float32_to_wav_bytes, create_app


def test_wav_and_pcm_encoding():
    t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)

    wav_bytes = _float32_to_wav_bytes(audio, 24000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 6000

    pcm_bytes = _float32_to_pcm_bytes(audio)
    assert len(pcm_bytes) == 6000 * 2


def test_fastapi_health_and_phonemize():
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    client = fastapi_testclient.TestClient(create_app(model_dir=None))

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ph = client.post("/v1/phonemize", json={"text": "سلام، سنڌي 2026۔"})
    assert r_ph.status_code == 200
    body = r_ph.json()
    assert "ٻه هزار ڇويهه" in body["normalized"]
    assert "səlɑːm" in body["ipa"]
