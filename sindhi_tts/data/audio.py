"""24 kHz mono audio preprocessing utilities for StyleTTS2 training."""

from __future__ import annotations

from typing import Tuple

import numpy as np

TARGET_SR = 24000


def _resample_linear_or_poly(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio using scipy.signal.resample_poly (fallback to librosa if installed)."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)

    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        return resample_poly(audio, up, down).astype(np.float32)
    except ImportError:
        import librosa

        return librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)


def trim_silence_with_pad(
    audio: np.ndarray,
    sr: int = TARGET_SR,
    *,
    top_db: float = 35.0,
    pad_ms: float = 60.0,
) -> np.ndarray:
    """Trim leading and trailing silence while keeping a small natural margin."""
    if audio.size == 0:
        return audio

    abs_audio = np.abs(audio)
    peak = float(np.max(abs_audio))
    if peak < 1e-6:
        return np.zeros(0, dtype=np.float32)

    # Energy threshold relative to peak (-top_db)
    threshold = peak * (10.0 ** (-top_db / 20.0))
    frame_len = max(1, int(sr * 0.02))  # 20 ms frames
    hop = max(1, frame_len // 2)

    active_start = 0
    active_end = len(audio)
    found = False

    for start in range(0, len(audio), hop):
        end = min(len(audio), start + frame_len)
        rms = float(np.sqrt(np.mean(audio[start:end] ** 2)))
        if rms >= threshold * 0.35:
            if not found:
                active_start = start
                found = True
            active_end = end

    if not found:
        return np.zeros(0, dtype=np.float32)

    pad = int(sr * (pad_ms / 1000.0))
    s = max(0, active_start - pad)
    e = min(len(audio), active_end + pad)
    return audio[s:e].astype(np.float32, copy=False)


def clean_and_resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    *,
    target_sr: int = TARGET_SR,
    top_db: float = 35.0,
    pad_ms: float = 60.0,
    target_peak: float = 0.92,
    min_duration_s: float = 0.8,
    max_duration_s: float = 12.0,
    min_rms: float = 0.005,
) -> Tuple[np.ndarray | None, str | None]:
    """Convert audio to clean 24 kHz mono float32 suitable for StyleTTS2.

    Returns:
        (processed_audio, reject_reason). If reject_reason is not None, the clip
        failed quality filtering and should be skipped.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        # Mix multi-channel to mono
        arr = np.mean(arr, axis=-1 if arr.shape[-1] <= 8 else 0).astype(np.float32)

    if arr.size == 0 or not np.isfinite(arr).all():
        return None, "empty_or_nonfinite"

    # Remove DC offset
    arr = arr - float(np.mean(arr))

    # Resample to StyleTTS2 24 kHz
    arr = _resample_linear_or_poly(arr, orig_sr, target_sr)

    # Trim silence with gentle padding
    arr = trim_silence_with_pad(arr, target_sr, top_db=top_db, pad_ms=pad_ms)
    if arr.size == 0:
        return None, "all_silent"

    dur = len(arr) / float(target_sr)
    if dur < min_duration_s:
        return None, "too_short"
    if dur > max_duration_s:
        return None, "too_long"

    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < min_rms:
        return None, "low_rms"

    # Peak normalize to target_peak (avoids clipping while keeping consistent gain)
    peak = float(np.max(np.abs(arr)))
    if peak > 0:
        arr = (arr / peak) * target_peak

    return arr.astype(np.float32), None
