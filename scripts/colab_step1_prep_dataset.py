"""Colab Step 1 (CPU runtime, ~0 compute units):
Prepare 24 kHz Male + Female Rasa Sindhi studio dataset for StyleTTS2,
harvest Perso-Arabic -> IPA lexicon from rasa_sindhi_5k_perso_arabic.csv,
and persist the ready-to-train archive to Google Drive.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

# 1. Ensure dependencies are installed
REQUIRED = ["datasets", "soundfile", "scipy", "pandas", "numpy", "pyyaml", "tqdm"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *REQUIRED])

# Always extract latest uploaded repo tarball so code updates take effect
REPO_DIR = Path("/content/sindhi-tts")
TAR_SRC = Path("/content/sindhi-tts-src.tar.gz")
if TAR_SRC.exists():
    with tarfile.open(TAR_SRC, "r:gz") as tf:
        tf.extractall("/content")
if REPO_DIR.exists() and str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from sindhi_tts.data.prepare_styletts2 import prepare_from_rasa_full

# 2. Verify Google Drive mount
DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive is not mounted. Run `colab drivemount -s <session>` first."

DRIVE_ASR_DS = DRIVE_ROOT / "sindhi_asr_datasets"
RASA_ARROW_DRIVE = DRIVE_ASR_DS / "rasa_sindhi_16k"
RASA_PA_CSV = DRIVE_ASR_DS / "rasa_sindhi_5k_perso_arabic.csv"
OUT_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2"
LOCAL_WORK_DIR = Path("/content/rasa_24k_styletts2")

assert RASA_ARROW_DRIVE.exists(), f"Missing {RASA_ARROW_DRIVE}"
assert RASA_PA_CSV.exists(), f"Missing {RASA_PA_CSV}"

# Default: 6,000 clips per speaker (6k Male + 6k Female = 12,000 studio clips, ~16-18 hrs)
# Override via env MAX_CLIPS_PER_SPEAKER=0 for all ~26,320 clips.
env_cap = int(os.environ.get("MAX_CLIPS_PER_SPEAKER", "6000"))
max_per_spk = None if env_cap <= 0 else env_cap

print(f"Preparing Rasa 24 kHz StyleTTS2 dataset (max_clips_per_speaker={max_per_spk})...")
stats = prepare_from_rasa_full(
    rasa_arrow_dir=RASA_ARROW_DRIVE,
    output_dir=LOCAL_WORK_DIR,
    parallel_perso_arabic_csv=RASA_PA_CSV,
    val_ratio=0.03,
    min_duration_s=0.8,
    max_duration_s=13.5,
    max_clips_per_speaker=max_per_spk,
)
print("=== Dataset Prep Complete ===")
print(json.dumps(stats, ensure_ascii=False, indent=2))

# Persist tarball + manifests + harvested lexicon to Drive
OUT_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
tar_path = OUT_DRIVE_DIR / "rasa_24k_styletts2.tar"
print(f"Packing tarball -> {tar_path} ...")
subprocess.check_call(["tar", "-cf", str(tar_path), "-C", str(LOCAL_WORK_DIR.parent), LOCAL_WORK_DIR.name])
for fname in ["train_list.txt", "val_list.txt", "OOD_texts.txt", "dataset_stats.json", "lexicon_rasa.json"]:
    src = LOCAL_WORK_DIR / fname
    if src.exists():
        shutil.copy2(src, OUT_DRIVE_DIR / fname)

print(f"Saved prepared 24 kHz StyleTTS2 archive + harvested lexicon to: {OUT_DRIVE_DIR}")
