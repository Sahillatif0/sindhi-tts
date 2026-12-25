"""Tests for 24 kHz audio cleaning and StyleTTS2 manifest generation."""

import numpy as np

from sindhi_tts.data.audio import TARGET_SR, clean_and_resample_audio
from sindhi_tts.data.prepare_styletts2 import write_styletts2_manifests
from sindhi_tts.text.symbols import find_oov_symbols


def test_clean_and_resample_16k_to_24k():
    orig_sr = 16000
    t = np.linspace(0.0, 2.0, orig_sr * 2, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    # Add leading and trailing silence
    padded = np.concatenate([np.zeros(orig_sr // 2, dtype=np.float32), tone, np.zeros(orig_sr // 2, dtype=np.float32)])

    cleaned, reason = clean_and_resample_audio(padded, orig_sr)
    assert reason is None
    assert cleaned is not None
    # Should be trimmed close to ~2.12s at 24 kHz
    dur = len(cleaned) / float(TARGET_SR)
    assert 1.9 <= dur <= 2.3
    assert np.isclose(np.max(np.abs(cleaned)), 0.92, atol=1e-3)


def test_reject_silent_and_too_short():
    silent = np.zeros(16000 * 2, dtype=np.float32)
    cleaned, reason = clean_and_resample_audio(silent, 16000)
    assert cleaned is None
    assert reason == "all_silent"

    short_t = np.linspace(0.0, 0.2, 3200, endpoint=False, dtype=np.float32)
    short_tone = 0.3 * np.sin(2 * np.pi * 220.0 * short_t).astype(np.float32)
    cleaned2, reason2 = clean_and_resample_audio(short_tone, 16000)
    assert cleaned2 is None
    assert reason2 == "too_short"


def test_write_styletts2_manifests(tmp_path):
    entries = [(f"utt_{i:04d}.wav", "sɪndʱiː ɓoliː.", i % 2) for i in range(40)]
    stats = write_styletts2_manifests(entries, tmp_path, val_ratio=0.1, min_val=4, max_val=10)
    assert stats["total_clips"] == 40
    assert stats["train_clips"] == 36
    assert stats["val_clips"] == 4
    assert stats["num_speakers"] == 2

    train_lines = (tmp_path / "train_list.txt").read_text(encoding="utf-8").strip().splitlines()
    val_lines = (tmp_path / "val_list.txt").read_text(encoding="utf-8").strip().splitlines()
    ood_lines = (tmp_path / "OOD_texts.txt").read_text(encoding="utf-8").strip().splitlines()

    assert len(train_lines) == 36
    assert len(val_lines) == 4
    assert len(ood_lines) >= 10
    for line in ood_lines:
        ipa_part = line.split("|", 1)[0]
        assert find_oov_symbols(ipa_part) == []
