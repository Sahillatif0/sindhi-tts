"""Colab Step 2 (T4 or L4 GPU, ~5-10 compute units):
Fine-tune StyleTTS2's AuxiliaryASR text aligner on our 24 kHz Sindhi IPA dataset.

A dedicated Sindhi aligner ensures crisp frame-level duration alignment for
Sindhi implosives (ɓ ʄ ɗ ɠ), retroflexes, and aspirates.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# 1. Dependencies & GPU check
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "torch", "torchaudio", "soundfile", "librosa", "pyyaml", "munch", "einops", "nltk",
])

import torch

assert torch.cuda.is_available(), "GPU required for AuxiliaryASR fine-tuning (use T4 or L4)."
print(f"GPU: {torch.cuda.get_device_name(0)}")

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive not mounted."

DATA_TAR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2" / "rasa_24k_styletts2.tar"
assert DATA_TAR.exists(), f"Run colab_step1_prep_dataset.py first (missing {DATA_TAR})."

LOCAL_DATA = Path("/content/sindhi_tts_data")
if not (LOCAL_DATA / "train_list.txt").exists():
    print("Extracting 24 kHz dataset to fast local NVMe...")
    subprocess.check_call(["tar", "-xf", str(DATA_TAR), "-C", "/content"])
    if Path("/content/rasa_24k_styletts2").exists() and not LOCAL_DATA.exists():
        shutil.move("/content/rasa_24k_styletts2", str(LOCAL_DATA))

# 2. Clone yl4579/AuxiliaryASR
ASR_DIR = Path("/content/AuxiliaryASR")
if not ASR_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/AuxiliaryASR.git", str(ASR_DIR)])

# 3. Also pull StyleTTS2 pretrained ASR weights for warm-start
STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR)])

# 4. Prepare AuxiliaryASR train/val lists (AuxiliaryASR uses `wav_path|ipa` with full or relative paths)
def _rewrite_for_aux_asr(src: Path, dst: Path, wav_root: Path) -> None:
    lines_out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 2:
            wav_full = str(wav_root / parts[0])
            lines_out.append(f"{wav_full}|{parts[1]}")
    dst.write_text("\n".join(lines_out) + "\n", encoding="utf-8")


_rewrite_for_aux_asr(LOCAL_DATA / "train_list.txt", ASR_DIR / "Data" / "sindhi_train.txt", LOCAL_DATA / "wavs")
_rewrite_for_aux_asr(LOCAL_DATA / "val_list.txt", ASR_DIR / "Data" / "sindhi_val.txt", LOCAL_DATA / "wavs")

# 5. Write Sindhi AuxiliaryASR config (matching StyleTTS2 24 kHz mel params & 178-token IPA table)
OUT_DRIVE_ASR = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr"
OUT_DRIVE_ASR.mkdir(parents=True, exist_ok=True)

asr_cfg = {
    "log_dir": str(OUT_DRIVE_ASR),
    "save_freq": 5,
    "device": "cuda",
    "epochs": 40,
    "batch_size": 32,
    "pretrained_model": str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth"),
    "train_data": str(ASR_DIR / "Data" / "sindhi_train.txt"),
    "val_data": str(ASR_DIR / "Data" / "sindhi_val.txt"),
    "preprocess_params": {
        "sr": 24000,
        "spect_params": {
            "n_fft": 2048,
            "win_length": 1200,
            "hop_length": 300,
        },
    },
    "model_params": {
        "input_dim": 80,
        "hidden_dim": 256,
        "n_token": 178,
        "token_embedding_dim": 256,
    },
    "optimizer_params": {
        "lr": 0.0005,
    },
}

cfg_path = ASR_DIR / "Configs" / "config_sindhi.yml"
with cfg_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(asr_cfg, f, sort_keys=False)

print(f"Starting AuxiliaryASR fine-tuning -> checkpoints saved to {OUT_DRIVE_ASR}")
subprocess.check_call(
    [sys.executable, "train.py", "--config_path", str(cfg_path)],
    cwd=str(ASR_DIR),
)

# Symlink/copy latest checkpoint as epoch_best.pth
ckpts = sorted(OUT_DRIVE_ASR.glob("epoch_*.pth"))
if ckpts:
    shutil.copy2(ckpts[-1], OUT_DRIVE_ASR / "epoch_best.pth")
    print(f"Saved best Sindhi AuxiliaryASR aligner: {OUT_DRIVE_ASR / 'epoch_best.pth'}")
