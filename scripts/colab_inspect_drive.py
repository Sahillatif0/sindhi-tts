"""Quick Colab diagnostic to inspect Rasa / Sindhi datasets on Google Drive."""

import glob
import os
import tarfile
from pathlib import Path

import pandas as pd

# Extract uploaded sindhi-tts repo if present
tar_src = Path("/content/sindhi-tts-src.tar.gz")
if tar_src.exists() and not Path("/content/sindhi-tts").exists():
    with tarfile.open(tar_src, "r:gz") as tf:
        tf.extractall("/content")
    print("Extracted /content/sindhi-tts")

drive_root = Path("/content/drive/MyDrive")
assert drive_root.exists(), "Google Drive is NOT mounted yet!"

print("=== Drive Sindhi/TTS/Rasa folders ===")
for p in sorted(drive_root.iterdir()):
    name = p.name.lower()
    if any(k in name for k in ("sindhi", "rasa", "tts", "asr")):
        print(" ", p)

ds_dir = drive_root / "sindhi_asr_datasets"
if ds_dir.exists():
    print("=== sindhi_asr_datasets ===")
    for p in sorted(ds_dir.iterdir()):
        print(" ", p.name)

csvs = sorted(glob.glob(str(drive_root / "**" / "rasa*sindhi*.csv"), recursive=True))
print("=== Rasa CSVs ===", csvs)
if csvs:
    df = pd.read_csv(csvs[0])
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("Sample row 0:", df.iloc[0].to_dict())
    for col in ("speaker", "speaker_id", "gender", "style"):
        if col in df.columns:
            print(f"{col} counts:", df[col].value_counts().head(15).to_dict())
