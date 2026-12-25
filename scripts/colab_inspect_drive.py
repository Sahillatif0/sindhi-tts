"""Inspect all Rasa Sindhi CSVs and Arrow datasets on Google Drive."""

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

ds_dir = Path("/content/drive/MyDrive/sindhi_asr_datasets")

print("=== CSV Files ===")
for csv_path in sorted(ds_dir.glob("*.csv")):
    try:
        df = pd.read_csv(csv_path)
        print(f"\n-- {csv_path.name}: shape={df.shape}, cols={list(df.columns)}")
        if len(df) > 0:
            row0 = {k: str(v)[:80] for k, v in df.iloc[0].to_dict().items()}
            print("   row0:", row0)
        for col in ("filename", "speaker", "speaker_id", "gender", "style"):
            if col in df.columns:
                if col == "filename":
                    prefixes = df["filename"].astype(str).str.extract(r"^([A-Z]+_[A-Z]+)")[0].value_counts().to_dict()
                    print("   filename prefixes:", prefixes)
                else:
                    print(f"   {col}:", df[col].value_counts().head(10).to_dict())
    except Exception as e:
        print(f"-- {csv_path.name}: ERROR {e}")

print("\n=== Arrow / Dataset Dirs ===")
for name in ("rasa_sindhi_16k", "ch_rasa_sindhi_16k_perso_arabic"):
    p = ds_dir / name
    if not p.exists():
        continue
    try:
        if (p / "dataset_info.json").exists() or (p / "dataset_dict.json").exists():
            obj = load_from_disk(str(p))
        else:
            arrows = sorted(p.glob("*.arrow"))
            obj = concatenate_datasets([Dataset.from_file(str(a)) for a in arrows])
        if isinstance(obj, DatasetDict):
            print(f"\n-- {name}: DatasetDict splits={ {k: len(v) for k, v in obj.items()} }")
            ds = obj[next(iter(obj.keys()))]
        else:
            print(f"\n-- {name}: Dataset len={len(obj)}")
            ds = obj
        print("   columns:", ds.column_names)
        sample = ds[0]
        if "audio" in sample:
            a = sample["audio"]
            print(f"   audio[0]: sr={a['sampling_rate']}, len={len(a['array'])} ({len(a['array'])/a['sampling_rate']:.2f}s)")
        for k, v in sample.items():
            if k != "audio":
                print(f"   {k}: {str(v)[:100]}")
        if "speaker" in ds.column_names:
            print("   speakers:", pd.Series(ds["speaker"]).value_counts().to_dict())
        if "gender" in ds.column_names:
            print("   gender:", pd.Series(ds["gender"]).value_counts().to_dict())
        if "style" in ds.column_names:
            print("   style:", pd.Series(ds["style"]).value_counts().to_dict())
    except Exception as e:
        print(f"-- {name}: ERROR {e}")
