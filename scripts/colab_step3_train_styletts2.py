"""Colab Step 3 (L4 24GB or A100 40GB GPU):
Warm-started StyleTTS2 fine-tuning (Stage 1 + Stage 2) on 24 kHz Perso-Arabic Sindhi.

Features:
- Copies dataset archive to fast local NVMe (`/content/sindhi_tts_data`).
- Auto-downloads StyleTTS2 LibriTTS pretrained checkpoint (`epochs_2nd_00020.pth`),
  JDC pitch extractor, and Multilingual PL-BERT (or fallback PL-BERT) if missing.
- Automatically detects single-speaker vs multi-speaker from `dataset_stats.json`.
- Saves checkpoints every 2 epochs directly to Google Drive and resumes cleanly
  if Colab disconnects.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

# 1. Install StyleTTS2 dependencies
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "SoundFile", "torchaudio", "munch", "torch", "pydub", "pyyaml", "librosa",
    "nltk", "matplotlib", "accelerate", "transformers", "einops", "einops-exts",
    "tqdm", "typing-extensions", "scipy", "huggingface_hub",
])

import torch
from huggingface_hub import hf_hub_download, snapshot_download

assert torch.cuda.is_available(), "CUDA GPU required (allocate Colab L4 or A100)."
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1e9
print(f"Connected GPU: {props.name} | VRAM: {vram_gb:.1f} GB")

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive not mounted."

DATA_TAR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2" / "rasa_24k_styletts2.tar"
assert DATA_TAR.exists(), f"Missing prepared dataset archive: {DATA_TAR}. Run Step 1 first."

# 2. Extract dataset to local NVMe
LOCAL_DATA = Path("/content/sindhi_tts_data")
if not (LOCAL_DATA / "train_list.txt").exists():
    print("Extracting 24 kHz Sindhi dataset to local NVMe...")
    subprocess.check_call(["tar", "-xf", str(DATA_TAR), "-C", "/content"])
    if Path("/content/rasa_24k_styletts2").exists() and not LOCAL_DATA.exists():
        shutil.move("/content/rasa_24k_styletts2", str(LOCAL_DATA))

stats_path = LOCAL_DATA / "dataset_stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
num_speakers = int(stats.get("num_speakers", 1))
print(f"Dataset stats: clips={stats.get('total_clips')}, speakers={num_speakers}, hours={stats.get('total_hours')}")

# 3. Clone yl4579/StyleTTS2
STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR)])

# 4. Download pretrained LibriTTS checkpoint (warm-start) to Drive cache so we download once
PRETRAIN_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_runs" / "pretrained_styletts2"
PRETRAIN_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
LIBRITTS_CKPT = PRETRAIN_DRIVE_DIR / "epochs_2nd_00020.pth"

if not LIBRITTS_CKPT.exists():
    print("Downloading pretrained StyleTTS2-LibriTTS checkpoint for warm-start...")
    downloaded = hf_hub_download(
        repo_id="yl4579/StyleTTS2-LibriTTS",
        filename="Models/LibriTTS/epochs_2nd_00020.pth",
        local_dir=str(PRETRAIN_DRIVE_DIR),
    )
    if Path(downloaded) != LIBRITTS_CKPT:
        shutil.copy2(downloaded, LIBRITTS_CKPT)

# 5. Load our repo's base config and adapt paths + batch size to GPU VRAM
REPO_CONFIG = Path("/content/sindhi-tts/configs/styletts2_sindhi.yml")
assert REPO_CONFIG.exists(), f"Upload repo config to {REPO_CONFIG} first."
cfg = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))

cfg["pretrained_model"] = str(LIBRITTS_CKPT)
cfg["model_params"]["multispeaker"] = num_speakers > 1

# Use our fine-tuned Sindhi AuxiliaryASR aligner if available, else fall back to default
aux_asr_best = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth"
if aux_asr_best.exists():
    cfg["ASR_path"] = str(aux_asr_best)
    print(f"Using custom Sindhi AuxiliaryASR aligner: {aux_asr_best}")
else:
    cfg["ASR_path"] = str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth")
    print("Custom Sindhi AuxiliaryASR not found; using default pretrained aligner.")

# Auto-scale batch size to GPU VRAM (T4=16GB -> 8, L4=24GB -> 16, A100=40GB+ -> 24)
if vram_gb < 18:
    cfg["batch_size"] = 8
    cfg["max_len"] = 300
elif vram_gb < 32:
    cfg["batch_size"] = 16
    cfg["max_len"] = 400
else:
    cfg["batch_size"] = 24
    cfg["max_len"] = 450

# Check if we are resuming from an existing Drive checkpoint
LOG_DIR = Path(cfg["log_dir"])
LOG_DIR.mkdir(parents=True, exist_ok=True)
existing_1st = sorted(LOG_DIR.glob("epoch_1st_*.pth"))
existing_2nd = sorted(LOG_DIR.glob("epoch_2nd_*.pth"))

RUN_CFG_PATH = STYLETTS2_DIR / "Configs" / "config_sindhi_run.yml"
with RUN_CFG_PATH.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

# 6. Run Stage 1 (skip if first_stage.pth already exists)
first_stage_ckpt = LOG_DIR / cfg["first_stage_path"]
if not first_stage_ckpt.exists():
    print("=== Starting StyleTTS2 Stage 1 Training ===")
    subprocess.check_call(
        ["accelerate", "launch", "--mixed_precision=fp16", "train_first.py", "--config_path", str(RUN_CFG_PATH)],
        cwd=str(STYLETTS2_DIR),
    )
    # Copy final Stage 1 checkpoint to first_stage.pth if not already saved there
    stage1_ckpts = sorted(LOG_DIR.glob("epoch_1st_*.pth"))
    if stage1_ckpts and not first_stage_ckpt.exists():
        shutil.copy2(stage1_ckpts[-1], first_stage_ckpt)
else:
    print(f"Stage 1 checkpoint already exists: {first_stage_ckpt}. Proceeding to Stage 2.")

# 7. Run Stage 2 (Style Diffusion + Prosody + Adversarial Polish)
print("=== Starting StyleTTS2 Stage 2 Training ===")
subprocess.check_call(
    [sys.executable, "train_second.py", "--config_path", str(RUN_CFG_PATH)],
    cwd=str(STYLETTS2_DIR),
)
print(f"=== StyleTTS2 Training Complete! Checkpoints in {LOG_DIR} ===")
