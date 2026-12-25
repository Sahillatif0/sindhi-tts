"""Colab Step 1 (CPU runtime, ~0 compute units):
Prepare 24 kHz Perso-Arabic Sindhi Rasa dataset for StyleTTS2 and persist to Google Drive.

Run via OCI colab-cli:
    colab new -s tts-prep
    colab drivemount -s tts-prep
    colab exec -s tts-prep --timeout 0 -f scripts/colab_step1_prep_dataset.py
    colab stop -s tts-prep
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

# 1. Ensure dependencies are installed
REQUIRED = ["datasets", "soundfile", "scipy", "pandas", "numpy", "pyyaml", "tqdm"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *REQUIRED])

# Make sure our local sindhi_tts package is importable (uploaded to /content/sindhi-tts)
REPO_DIR = Path("/content/sindhi-tts")
if REPO_DIR.exists() and str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from sindhi_tts.data.prepare_styletts2 import prepare_from_rasa_and_csv

# 2. Verify Google Drive mount
DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive is not mounted. Run `colab drivemount -s <session>` first."

DRIVE_ASR_DS = DRIVE_ROOT / "sindhi_asr_datasets"
OUT_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2"
LOCAL_WORK_DIR = Path("/content/rasa_24k_styletts2")

# 3. Locate rasa_sindhi_5k_perso_arabic.csv on Drive
csv_candidates = [
    str(DRIVE_ASR_DS / "rasa_sindhi_5k_perso_arabic.csv"),
] + sorted(glob.glob(str(DRIVE_ROOT / "**" / "rasa_sindhi_5k_perso_arabic.csv"), recursive=True))
csv_candidates = [p for p in csv_candidates if os.path.exists(p)]
assert csv_candidates, "Could not find rasa_sindhi_5k_perso_arabic.csv on Google Drive."
RASA_CSV = csv_candidates[0]
print(f"Found Perso-Arabic Rasa CSV: {RASA_CSV}")

# 4. Locate Rasa Arrow dataset on Drive (preferring highest sample rate / >=5000 rows)
arrow_candidates = sorted(
    set(
        [str(DRIVE_ASR_DS / "rasa_sindhi_16k")]
        + [os.path.dirname(p) for p in glob.glob(str(DRIVE_ROOT / "**" / "dataset_info.json"), recursive=True)]
        + [os.path.dirname(p) for p in glob.glob(str(DRIVE_ROOT / "**" / "*.arrow"), recursive=True)]
    )
)
arrow_candidates = [
    d for d in arrow_candidates
    if os.path.exists(d) and "fleurs" not in d.lower() and "rasa" in d.lower()
]
assert arrow_candidates, f"Could not locate Rasa Arrow dataset on Drive under {DRIVE_ROOT}"
RASA_ARROW = arrow_candidates[0]
print(f"Found Rasa Arrow dataset: {RASA_ARROW}")

# 5. Build 24 kHz StyleTTS2 dataset locally on NVMe, then pack + copy to Drive
stats = prepare_from_rasa_and_csv(
    rasa_arrow_dir=RASA_ARROW,
    perso_arabic_csv=RASA_CSV,
    output_dir=LOCAL_WORK_DIR,
    prefer_devanagari_ipa=True,
    val_ratio=0.05,
    min_duration_s=0.8,
    max_duration_s=12.0,
)
print("=== Dataset Prep Complete ===")
print(json.dumps(stats, ensure_ascii=False, indent=2))

# Persist tarball + manifests to Drive (a single tar is 20x faster on Drive than 5000 small wavs)
OUT_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
tar_path = OUT_DRIVE_DIR / "rasa_24k_styletts2.tar"
subprocess.check_call(["tar", "-cf", str(tar_path), "-C", str(LOCAL_WORK_DIR.parent), LOCAL_WORK_DIR.name])
for fname in ["train_list.txt", "val_list.txt", "OOD_texts.txt", "dataset_stats.json", "lexicon_rasa.json"]:
    src = LOCAL_WORK_DIR / fname
    if src.exists():
        subprocess.check_call(["cp", str(src), str(OUT_DRIVE_DIR / fname)])

print(f"Saved prepared 24 kHz StyleTTS2 archive to: {tar_path}")
