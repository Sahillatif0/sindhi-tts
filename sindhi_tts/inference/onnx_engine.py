"""ONNX Runtime inference engine for Perso-Arabic Sindhi StyleTTS2.

Designed to run best on GPU (CUDA / DirectML / CoreML) AND fast on CPU-only
machines (via multi-threaded ONNX Runtime + optional INT8 quantized weights +
pre-extracted 256-dim speaker style vectors).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sindhi_tts.text.g2p import SindhiG2P
from sindhi_tts.text.normalizer import normalize_sindhi_text

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?۔؟])\s+|\n+")


def split_sindhi_sentences(text: str, max_chars: int = 240) -> List[str]:
    """Split long Perso-Arabic Sindhi text into prosody-friendly chunks."""
    norm = normalize_sindhi_text(text)
    if not norm:
        return []

    raw_chunks = [s.strip() for s in _SENTENCE_SPLIT_RE.split(norm) if s.strip()]
    chunks: List[str] = []
    for sent in raw_chunks:
        if len(sent) <= max_chars:
            chunks.append(sent)
            continue
        # Fall back to splitting on commas / semicolons / spaces
        sub_parts = re.split(r"(?<=[,;—])\s+", sent)
        buf = ""
        for part in sub_parts:
            if not buf:
                buf = part
            elif len(buf) + 1 + len(part) <= max_chars:
                buf = f"{buf} {part}"
            else:
                chunks.append(buf)
                buf = part
        if buf:
            chunks.append(buf)
    return chunks


def select_onnx_providers(
    device: str = "auto",
    available_providers: Sequence[str] | None = None,
) -> List[str]:
    """Choose optimal ONNX Runtime execution providers for GPU or CPU-only inference."""
    if available_providers is None:
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
    avail = set(available_providers)

    dev = device.lower().strip()
    if dev == "cpu":
        return ["CPUExecutionProvider"]
    if dev == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    if dev in {"dml", "directml"}:
        return ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]
    if dev == "coreml":
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"] if "CoreMLExecutionProvider" in avail else ["CPUExecutionProvider"]

    # Auto mode: prefer GPU accelerators, always fall back cleanly to CPU
    ordered: List[str] = []
    for candidate in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
        if candidate in avail:
            ordered.append(candidate)
    ordered.append("CPUExecutionProvider")
    return ordered


class SindhiTTSOnnx:
    """High-accuracy local Perso-Arabic Sindhi TTS (GPU + CPU-only via ONNX Runtime)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "auto",
        prefer_int8_on_cpu: bool = True,
        num_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing ONNX bundle config: {cfg_path}")

        self.config: Dict[str, object] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.sample_rate: int = int(self.config.get("sample_rate", 24000))

        # Load lexicon-enriched Sindhi G2P
        lex_rel = self.config.get("lexicon")
        lex_path = (self.model_dir / str(lex_rel)) if lex_rel else None
        self.g2p = SindhiG2P(custom_lexicon=lex_path if (lex_path and lex_path.exists()) else None)

        # Select providers and FP32 vs INT8 model file
        self.providers = select_onnx_providers(device)
        using_cpu_only = self.providers == ["CPUExecutionProvider"]

        int8_rel = self.config.get("onnx_int8")
        fp32_rel = str(self.config.get("onnx_fp32", "sindhi_styletts2.onnx"))
        if using_cpu_only and prefer_int8_on_cpu and int8_rel and (self.model_dir / str(int8_rel)).exists():
            self.onnx_path = self.model_dir / str(int8_rel)
        else:
            self.onnx_path = self.model_dir / fp32_rel

        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model file: {self.onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is None:
            num_threads = max(1, (os.cpu_count() or 4) // 2)
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=self.providers,
        )

        # Load pre-extracted speaker style vectors (.npy)
        self.voices: Dict[str, np.ndarray] = {}
        voices_cfg = self.config.get("voices") or {}
        if isinstance(voices_cfg, dict):
            for name, rel in voices_cfg.items():
                vp = self.model_dir / str(rel)
                if vp.exists():
                    vec = np.load(vp).astype(np.float32).reshape(1, 256)
                    self.voices[str(name)] = vec

        self.default_voice: str | None = (
            str(self.config["default_voice"])
            if self.config.get("default_voice") in self.voices
            else next(iter(self.voices.keys()), None)
        )

    def available_voices(self) -> List[str]:
        return sorted(self.voices.keys())

    def _get_style(self, voice: str | None) -> np.ndarray:
        if not self.voices:
            return np.zeros((1, 256), dtype=np.float32)
        name = voice or self.default_voice
        if name not in self.voices:
            raise ValueError(f"Unknown voice '{name}'. Available: {self.available_voices()}")
        return self.voices[name]

    def synthesize_chunk(
        self,
        text_chunk: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> np.ndarray:
        """Synthesize a single normalized Sindhi sentence chunk to 24 kHz float32 audio."""
        token_ids = self.g2p.text_to_tokens(text_chunk)
        if not token_ids:
            return np.zeros(0, dtype=np.float32)

        # StyleTTS2 expects BOS=0 and EOS=0 padding tokens around the sequence
        tokens = np.array([[0, *token_ids, 0]], dtype=np.int64)
        style = self._get_style(voice)
        speed_arr = np.array([float(speed)], dtype=np.float32)

        outputs = self.session.run(
            ["audio"],
            {"tokens": tokens, "style": style, "speed": speed_arr},
        )
        audio = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        return audio

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        pause_ms: int = 180,
    ) -> Tuple[np.ndarray, int]:
        """Synthesize arbitrary Perso-Arabic Sindhi text to (waveform, sample_rate)."""
        chunks = split_sindhi_sentences(text)
        if not chunks:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        pause = np.zeros(int(self.sample_rate * (pause_ms / 1000.0)), dtype=np.float32)
        segments: List[np.ndarray] = []
        for idx, chunk in enumerate(chunks):
            wav = self.synthesize_chunk(chunk, voice=voice, speed=speed)
            if wav.size > 0:
                if segments and idx > 0:
                    segments.append(pause)
                segments.append(wav)

        if not segments:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        full = np.concatenate(segments, axis=0)
        peak = float(np.max(np.abs(full)))
        if peak > 0.99:
            full = (full / peak) * 0.95
        return full.astype(np.float32), self.sample_rate

    def synthesize_to_file(
        self,
        text: str,
        out_path: str | Path,
        *,
        voice: str | None = None,
        speed: float = 1.0,
    ) -> Path:
        """Synthesize Perso-Arabic Sindhi text and write a 24 kHz WAV file."""
        import soundfile as sf

        audio, sr = self.synthesize(text, voice=voice, speed=speed)
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dst), audio, sr, subtype="PCM_16")
        return dst
