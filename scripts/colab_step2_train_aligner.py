"""Colab Step 2 (L4 GPU, ~2-4 compute units):
Fine-tune StyleTTS2's AuxiliaryASR text aligner on our 24 kHz Sindhi IPA dataset.

Matches `StyleTTS2/Utils/ASR/config.yml` (n_token=178, hidden_dim=256,
token_embedding_dim=512) verbatim and uses our locked 178-token IPA table so
StyleTTS2 Stage 1 & 2 get crisp frame-level duration alignment for Sindhi
implosives (ɓ ʄ ɗ ɠ), retroflexes, and aspirates.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

# PyTorch 2.6+ defaults torch.load(..., weights_only=True) which breaks legacy StyleTTS2 ckpts
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# 1. Dependencies & GPU check
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "soundfile", "librosa", "pyyaml", "munch", "einops", "nltk", "tensorboard",
])

import torch

assert torch.cuda.is_available(), "GPU required for AuxiliaryASR fine-tuning (use L4 or T4)."
print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Extract latest sindhi-tts repo if uploaded
REPO_DIR = Path("/content/sindhi-tts")
TAR_SRC = Path("/content/sindhi-tts-src.tar.gz")
if TAR_SRC.exists():
    with tarfile.open(TAR_SRC, "r:gz") as tf:
        tf.extractall("/content")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from sindhi_tts.text.symbols import SYMBOL_TO_ID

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

# 2. Clone yl4579/AuxiliaryASR and yl4579/StyleTTS2
ASR_DIR = Path("/content/AuxiliaryASR")
if not ASR_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/AuxiliaryASR.git", str(ASR_DIR)])

STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR)])

# 3. Write locked 178-token word_index_dict.txt matching StyleTTS2/text_utils.py
word_dict_path = ASR_DIR / "word_index_dict_sindhi.txt"
with word_dict_path.open("w", encoding="utf-8", newline="\n") as f:
    writer = csv.writer(f, quoting=csv.QUOTE_ALL)
    for sym, idx in SYMBOL_TO_ID.items():
        writer.writerow([sym, idx])

# 4. Prepare AuxiliaryASR train/val lists (`full_wav_path|ipa|speaker_id`)
def _rewrite_for_aux_asr(src: Path, dst: Path, wav_root: Path) -> None:
    lines_out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 3:
            wav_full = str(wav_root / parts[0])
            lines_out.append(f"{wav_full}|{parts[1]}|{parts[2]}")
    dst.write_text("\n".join(lines_out) + "\n", encoding="utf-8")


(ASR_DIR / "Data").mkdir(exist_ok=True)
_rewrite_for_aux_asr(LOCAL_DATA / "train_list.txt", ASR_DIR / "Data" / "sindhi_train.txt", LOCAL_DATA / "wavs")
_rewrite_for_aux_asr(LOCAL_DATA / "val_list.txt", ASR_DIR / "Data" / "sindhi_val.txt", LOCAL_DATA / "wavs")

# 5. Patch AuxiliaryASR meldataset.py so character-level IPA strings are tokenized directly
# (without running English g2p / whitespace splitting)
melds_path = ASR_DIR / "meldataset.py"
melds_code = melds_path.read_text(encoding="utf-8")
if "SINDHI_IPA_PATCHED" not in melds_code:
    # Ensure TextCleaner maps every IPA char directly using our 178-token dict
    patch_snippet = (
        "# SINDHI_IPA_PATCHED\n"
        "from sindhi_tts.text.symbols import TextCleaner as _SindhiTextCleaner\n"
    )
    melds_code = patch_snippet + melds_code
    # Replace TextCleaner instantiation if present so char-level IPA works out-of-the-box
    melds_code = melds_code.replace("self.text_cleaner = TextCleaner(word_index_dict_path)", "self.text_cleaner = _SindhiTextCleaner()")
    melds_code = melds_code.replace("self.text_cleaner = TextCleaner()", "self.text_cleaner = _SindhiTextCleaner()")
    melds_path.write_text(melds_code, encoding="utf-8")

# 6. Load StyleTTS2's exact ASR model_params (hidden_dim=256, token_embedding_dim=512, n_token=178)
base_asr_cfg_path = STYLETTS2_DIR / "Utils" / "ASR" / "config.yml"
base_asr_cfg = yaml.safe_load(base_asr_cfg_path.read_text(encoding="utf-8"))
model_params = base_asr_cfg.get("model_params", {
    "input_dim": 80,
    "hidden_dim": 256,
    "n_token": 178,
    "token_embedding_dim": 512,
})

OUT_DRIVE_ASR = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr"
OUT_DRIVE_ASR.mkdir(parents=True, exist_ok=True)

asr_cfg = {
    "log_dir": str(OUT_DRIVE_ASR),
    "save_freq": 5,
    "device": "cuda",
    "epochs": 25,
    "batch_size": 32,
    "pretrained_model": str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth"),
    "train_data": str(ASR_DIR / "Data" / "sindhi_train.txt"),
    "val_data": str(ASR_DIR / "Data" / "sindhi_val.txt"),
    "word_index_dict_path": str(word_dict_path),
    "phonemize": False,
    "preprocess_params": {
        "sr": 24000,
        "spect_params": {
            "n_fft": 2048,
            "win_length": 1200,
            "hop_length": 300,
        },
    },
    "model_params": model_params,
    "optimizer_params": {
        "lr": 0.0005,
    },
}

cfg_path = ASR_DIR / "Configs" / "config_sindhi.yml"
with cfg_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(asr_cfg, f, sort_keys=False)

env = os.environ.copy()
env["PYTHONPATH"] = f"{REPO_DIR}:{ASR_DIR}:" + env.get("PYTHONPATH", "")
env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

print(f"Starting AuxiliaryASR fine-tuning (25 epochs) -> {OUT_DRIVE_ASR}", flush=True)
subprocess.check_call(
    [sys.executable, "train.py", "--config_path", str(cfg_path)],
    cwd=str(ASR_DIR),
    env=env,
)

ckpts = sorted(OUT_DRIVE_ASR.glob("epoch_*.pth"))
if ckpts:
    shutil.copy2(ckpts[-1], OUT_DRIVE_ASR / "epoch_best.pth")
    print(f"Saved best Sindhi AuxiliaryASR aligner: {OUT_DRIVE_ASR / 'epoch_best.pth'}")
