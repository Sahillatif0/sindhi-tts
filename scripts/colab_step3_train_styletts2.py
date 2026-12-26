"""Colab Step 3 (L4 24GB or A100 40GB GPU):
Warm-started StyleTTS2 fine-tuning (`train_finetune_accelerate.py`) on 24 kHz
Male + Female Rasa Sindhi studio dataset (~18 hours, 12,000 clips).

Features:
- Sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for PyTorch 2.6+ compatibility.
- Uses HiFi-GAN 24 kHz decoder matching `yl4579/StyleTTS2-LibriTTS/epochs_2nd_00020.pth`
  for fast transfer learning AND clean ONNX export (GPU + CPU-only).
- Patches `train_finetune_accelerate.py` with `ignore_modules=['text_aligner']`
  during LibriTTS warm-start so our trained Sindhi AuxiliaryASR aligner is preserved.
- Auto-resumes from the latest Drive checkpoint (`epoch_2nd_*.pth`) if interrupted.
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

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# 1. Install StyleTTS2 dependencies (including monotonic_align Cython extension)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "SoundFile", "munch", "pydub", "pyyaml", "librosa", "nltk", "matplotlib",
    "accelerate", "transformers", "einops", "einops-exts", "tqdm",
    "typing-extensions", "scipy", "huggingface_hub", "tensorboard", "cython",
])
try:
    import monotonic_align  # noqa: F401
except ImportError:
    print("Installing monotonic_align...", flush=True)
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
            "git+https://github.com/resemble-ai/monotonic_align.git",
        ])
    except subprocess.CalledProcessError:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/resemble-ai/monotonic_align.git",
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

# 2. Extract dataset to fast local NVMe if not already present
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

# 3. Clone yl4579/StyleTTS2 (or reset train_finetune_accelerate.py cleanly before patching)
STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR),
    ])
else:
    subprocess.check_call(["git", "checkout", "--", "train_finetune_accelerate.py"], cwd=str(STYLETTS2_DIR))

# Patch train_finetune_accelerate.py to preserve our trained Sindhi text_aligner when warm-starting from LibriTTS
ft_path = STYLETTS2_DIR / "train_finetune_accelerate.py"
ft_code = ft_path.read_text(encoding="utf-8")
old_load = (
    "    if load_pretrained:\n"
    "        model, optimizer, start_epoch, iters = load_checkpoint(model,  optimizer, config['pretrained_model'],\n"
    "                                    load_only_params=config.get('load_only_params', True))"
)
new_load = (
    "    if load_pretrained:\n"
    "        _ignore_mods = ['text_aligner'] if ('LibriTTS' in str(config['pretrained_model']) or 'pretrained_styletts2' in str(config['pretrained_model'])) else []\n"
    "        print(f'Loading pretrained checkpoint {config[\"pretrained_model\"]} (ignore_modules={_ignore_mods})', flush=True)\n"
    "        model, optimizer, start_epoch, iters = load_checkpoint(model,  optimizer, config['pretrained_model'],\n"
    "                                    load_only_params=config.get('load_only_params', True), ignore_modules=_ignore_mods)"
)
assert old_load in ft_code, "Expected load_checkpoint block not found in train_finetune_accelerate.py"
ft_path.write_text(ft_code.replace(old_load, new_load, 1), encoding="utf-8")

# Patch WavLMLoss to run in fp16 autocast with no_grad on real wav (~3 GB VRAM saved on T4 15 GB)
if vram_gb < 18:
    import re as _re
    losses_path = STYLETTS2_DIR / "losses.py"
    losses_code = losses_path.read_text(encoding="utf-8")
    if "torch.amp.autocast('cuda', dtype=torch.float16)" not in losses_code:
        losses_code_new, n_rec = _re.subn(
            r"(?m)^([ \t]*)(y_rec_embeddings\s*=\s*self\.wavlm\([^\n]+)$",
            r"\1with torch.amp.autocast('cuda', dtype=torch.float16):\n\1    \2",
            losses_code,
        )
        losses_code_new, n_wav = _re.subn(
            r"(?m)^([ \t]*)(wav_embeddings\s*=\s*self\.wavlm\([^\n]+)$",
            r"\1with torch.amp.autocast('cuda', dtype=torch.float16), torch.no_grad():\n\1    \2",
            losses_code_new,
        )
        assert n_rec > 0, "Could not patch WavLMLoss in losses.py for T4 FP16"
        losses_path.write_text(losses_code_new, encoding="utf-8")
        print(f"Patched WavLMLoss -> FP16 + no_grad on real wav (y_rec={n_rec}, wav={n_wav})", flush=True)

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

cfg["model_params"]["multispeaker"] = num_speakers > 1

# Auto-resume from latest Sindhi checkpoint if already present on Drive; else warm-start from LibriTTS
LOG_DIR = Path(cfg["log_dir"])
LOG_DIR.mkdir(parents=True, exist_ok=True)
existing_ckpts = sorted(LOG_DIR.glob("epoch_2nd_*.pth"))
if existing_ckpts:
    cfg["pretrained_model"] = str(existing_ckpts[-1])
    cfg["load_only_params"] = False
    print(f"Resuming Sindhi StyleTTS2 from Drive checkpoint: {existing_ckpts[-1]}", flush=True)
else:
    cfg["pretrained_model"] = str(LIBRITTS_CKPT)
    cfg["load_only_params"] = True
    print(f"Warm-starting Sindhi StyleTTS2 from LibriTTS: {LIBRITTS_CKPT}", flush=True)

aux_asr_best = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth"
if aux_asr_best.exists():
    cfg["ASR_path"] = str(aux_asr_best)
    print(f"Using trained Sindhi AuxiliaryASR aligner: {aux_asr_best}", flush=True)
else:
    cfg["ASR_path"] = str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth")
    print("Custom Sindhi AuxiliaryASR not found; using default aligner.", flush=True)

# Tune batch size for T4 (16GB), L4 (24GB), A100 (40GB), or H100/A100-80GB
# L4 uses max_len=220 so Style Diffusion (diff_epoch=2) + WavLM SLM (joint_epoch=4) have ~4 GB VRAM headroom
if vram_gb < 18:
    cfg["batch_size"] = 2
    cfg["max_len"] = 120
    cfg["slmadv_params"]["min_len"] = 90
    cfg["slmadv_params"]["max_len"] = 120
elif vram_gb < 32:
    cfg["batch_size"] = 2
    cfg["max_len"] = 220
elif vram_gb < 60:
    cfg["batch_size"] = 6
    cfg["max_len"] = 360
else:
    cfg["batch_size"] = 12
    cfg["max_len"] = 420

RUN_CFG_PATH = STYLETTS2_DIR / "Configs" / "config_sindhi_ft.yml"
with RUN_CFG_PATH.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

env = os.environ.copy()
env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
env["PYTHONUNBUFFERED"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("=== Starting StyleTTS2 Warm-Started Fine-Tuning (HiFi-GAN 24 kHz) ===", flush=True)
cmd = [
    "accelerate", "launch",
    "--mixed_precision=fp16",
    "--num_processes=1",
    "train_finetune_accelerate.py",
    "--config_path", str(RUN_CFG_PATH),
]
proc = subprocess.Popen(
    cmd,
    cwd=str(STYLETTS2_DIR),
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

print(f"=== StyleTTS2 Fine-Tuning Complete! Checkpoints saved in {LOG_DIR} ===", flush=True)
