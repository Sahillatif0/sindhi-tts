"""Colab Step 3 (L4 24GB or A100 40GB GPU):
Warm-started StyleTTS2 fine-tuning (Stage 1 + Stage 2) on 24 kHz Male + Female
Rasa Sindhi studio dataset (~18 hours, 12,000 clips).

Features:
- Sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for PyTorch 2.6+ compatibility.
- Extracts prepared 24 kHz dataset to fast local NVMe (`/content/sindhi_tts_data`).
- Auto-downloads pretrained StyleTTS2-LibriTTS checkpoint (`epochs_2nd_00020.pth`)
  once to Google Drive cache for fast transfer learning.
- Uses our fine-tuned Sindhi AuxiliaryASR aligner if present.
- Auto-resumes from existing Stage 1 / Stage 2 Drive checkpoints on disconnect.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

# PyTorch 2.6+ compatibility for legacy StyleTTS2 checkpoints
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# 1. Install StyleTTS2 dependencies
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "SoundFile", "munch", "pydub", "pyyaml", "librosa", "nltk", "matplotlib",
    "accelerate", "transformers", "einops", "einops-exts", "tqdm",
    "typing-extensions", "scipy", "huggingface_hub", "tensorboard",
])

import nltk
import torch
from huggingface_hub import hf_hub_download

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

assert torch.cuda.is_available(), "CUDA GPU required (allocate Colab L4 or A100)."
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1e9
print(f"Connected GPU: {props.name} | VRAM: {vram_gb:.1f} GB", flush=True)

# Extract latest sindhi-tts repo if uploaded
REPO_DIR = Path("/content/sindhi-tts")
TAR_SRC = Path("/content/sindhi-tts-src.tar.gz")
if TAR_SRC.exists():
    with tarfile.open(TAR_SRC, "r:gz") as tf:
        tf.extractall("/content")

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive not mounted."

DATA_TAR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2" / "rasa_24k_styletts2.tar"
assert DATA_TAR.exists(), f"Missing prepared dataset archive: {DATA_TAR}. Run Step 1 first."

# 2. Extract dataset to fast local NVMe
LOCAL_DATA = Path("/content/sindhi_tts_data")
if not (LOCAL_DATA / "train_list.txt").exists():
    print("Extracting 24 kHz Sindhi dataset to local NVMe...", flush=True)
    subprocess.check_call(["tar", "-xf", str(DATA_TAR), "-C", "/content"])
    if Path("/content/rasa_24k_styletts2").exists() and not LOCAL_DATA.exists():
        shutil.move("/content/rasa_24k_styletts2", str(LOCAL_DATA))

stats_path = LOCAL_DATA / "dataset_stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
num_speakers = int(stats.get("num_speakers", 2))
print(
    f"Dataset stats: clips={stats.get('total_clips')}, speakers={num_speakers}, "
    f"hours={stats.get('total_hours')}",
    flush=True,
)

# 3. Clone yl4579/StyleTTS2
STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR),
    ])

# 4. Download pretrained LibriTTS checkpoint (warm-start) once to Google Drive cache
PRETRAIN_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_runs" / "pretrained_styletts2"
PRETRAIN_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
LIBRITTS_CKPT = PRETRAIN_DRIVE_DIR / "epochs_2nd_00020.pth"

if not LIBRITTS_CKPT.exists():
    print("Downloading pretrained StyleTTS2-LibriTTS checkpoint for warm-start...", flush=True)
    downloaded = hf_hub_download(
        repo_id="yl4579/StyleTTS2-LibriTTS",
        filename="Models/LibriTTS/epochs_2nd_00020.pth",
        local_dir=str(PRETRAIN_DRIVE_DIR),
    )
    if Path(downloaded) != LIBRITTS_CKPT:
        shutil.copy2(downloaded, LIBRITTS_CKPT)

# 5. Load base config and adapt paths + batch size to GPU VRAM
REPO_CONFIG = REPO_DIR / "configs" / "styletts2_sindhi.yml"
assert REPO_CONFIG.exists(), f"Missing repo config at {REPO_CONFIG}"
cfg = yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))

cfg["pretrained_model"] = str(LIBRITTS_CKPT)
cfg["model_params"]["multispeaker"] = num_speakers > 1

aux_asr_best = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth"
if aux_asr_best.exists():
    cfg["ASR_path"] = str(aux_asr_best)
    print(f"Using custom Sindhi AuxiliaryASR aligner: {aux_asr_best}", flush=True)
else:
    cfg["ASR_path"] = str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth")
    print("Using default StyleTTS2 AuxiliaryASR aligner.", flush=True)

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

LOG_DIR = Path(cfg["log_dir"])
LOG_DIR.mkdir(parents=True, exist_ok=True)

RUN_CFG_PATH = STYLETTS2_DIR / "Configs" / "config_sindhi_run.yml"
with RUN_CFG_PATH.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

env = os.environ.copy()
env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
env["PYTHONUNBUFFERED"] = "1"


def _run_streaming(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


# 6. Run Stage 1 (skip if first_stage.pth already exists on Drive)
first_stage_ckpt = LOG_DIR / cfg["first_stage_path"]
if not first_stage_ckpt.exists():
    print("=== Starting StyleTTS2 Stage 1 Training ===", flush=True)
    _run_streaming(
        ["accelerate", "launch", "--mixed_precision=fp16", "train_first.py", "--config_path", str(RUN_CFG_PATH)],
        STYLETTS2_DIR,
    )
    stage1_ckpts = sorted(LOG_DIR.glob("epoch_1st_*.pth"))
    if stage1_ckpts and not first_stage_ckpt.exists():
        shutil.copy2(stage1_ckpts[-1], first_stage_ckpt)
else:
    print(f"Stage 1 checkpoint already exists: {first_stage_ckpt}. Proceeding to Stage 2.", flush=True)

# 7. Run Stage 2 (Style Diffusion + Prosody + Adversarial Polish)
print("=== Starting StyleTTS2 Stage 2 Training ===", flush=True)
_run_streaming(
    [sys.executable, "train_second.py", "--config_path", str(RUN_CFG_PATH)],
    STYLETTS2_DIR,
)
print(f"=== StyleTTS2 Training Complete! Checkpoints saved in {LOG_DIR} ===", flush=True)
