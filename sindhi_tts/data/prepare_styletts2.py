"""Build StyleTTS2 24 kHz training datasets (train_list.txt, val_list.txt, OOD_texts.txt).

Supports:
1. AI4Bharat Rasa Sindhi + Perso-Arabic CSV (e.g., rasa_sindhi_5k_perso_arabic.csv on Drive
   or direct `ai4bharat/Rasa` 48 kHz studio audio from Hugging Face).
2. Custom local LJSpeech-style folders (`metadata.csv` with `wav|perso_arabic_text[|speaker]`).

Outputs exact StyleTTS2 manifest lines:
    <wav_filename>|<ipa_phonemes>|<speaker_id>

Also harvests a Perso-Arabic -> IPA pronunciation lexicon whenever parallel
Devanagari transcripts are present alongside Perso-Arabic transcripts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from sindhi_tts.data.audio import TARGET_SR, clean_and_resample_audio
from sindhi_tts.text.devanagari_g2p import devanagari_to_ipa, harvest_lexicon_from_parallel
from sindhi_tts.text.g2p import SindhiG2P
from sindhi_tts.text.normalizer import normalize_sindhi_text
from sindhi_tts.text.symbols import find_oov_symbols

# Built-in OOD (out-of-distribution) Perso-Arabic Sindhi sentences for StyleTTS2 Stage 2
DEFAULT_OOD_SINDHI_SENTENCES: List[str] = [
    "سلام، توهان ڪيئن آهيو؟",
    "سنڌي ٻولي هڪ قديم ۽ شاهوڪار ٻولي آهي.",
    "اڄ موسم تمام سٺي ۽ خوشگوار آهي.",
    "ٻار اسڪول وڃي رهيا آهن ۽ ڪتاب پڙهي رهيا آهن.",
    "ڄامشورو، حيدرآباد، ۽ ڪراچي سنڌ جا اهم شهر آهن.",
    "پاڻي زندگيءَ لاءِ سڀ کان وڌيڪ ضروري آهي.",
    "ڳوٺ ۾ ماڻهو صبح جو سوير اٿندا آهن.",
    "ڏينهن رات محنت ڪرڻ سان ڪاميابي ضرور ملندي آهي.",
    "هي مقامي سنڌي آواز ٻه هزار ڇويهه ۾ تيار ڪيو ويو آهي.",
    "مهرباني ڪري پنهنجي ڳالهه واضح طور تي ٻڌايو.",
    "کير، ڦل، ۽ تازيون ڀاڄيون صحت لاءِ فائديمند آهن.",
    "گهر ۾ سڀ ڀاتي گڏجي خوشيءَ سان رهن ٿا.",
    "ڇا توهان کي هي نئون نظام پسند آيو؟",
    "توهان جو تمام گهڻو شڪريو.",
    "تعليم هر انسان جو بنيادي حق آهي.",
    "وقت تمام قيمتي آهي، ان کي ضايع نه ڪريو.",
]


def write_styletts2_manifests(
    entries: List[Tuple[str, str, int]],
    output_dir: str | Path,
    *,
    val_ratio: float = 0.05,
    min_val: int = 50,
    max_val: int = 250,
    seed: int = 42,
    g2p: SindhiG2P | None = None,
    ood_sentences: Iterable[str] | None = None,
) -> Dict[str, object]:
    """Write StyleTTS2 train_list.txt, val_list.txt, and OOD_texts.txt."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    g2p = g2p or SindhiG2P()

    rng = random.Random(seed)
    shuffled = list(entries)
    rng.shuffle(shuffled)

    n_val = max(min_val, min(max_val, int(round(len(shuffled) * val_ratio))))
    n_val = min(n_val, max(1, len(shuffled) // 5))

    val_entries = shuffled[:n_val]
    train_entries = shuffled[n_val:]

    train_path = out / "train_list.txt"
    val_path = out / "val_list.txt"
    ood_path = out / "OOD_texts.txt"

    for path, rows in ((train_path, train_entries), (val_path, val_entries)):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for wav_name, ipa, spk_id in rows:
                f.write(f"{wav_name}|{ipa}|{spk_id}\n")

    ood_list = list(ood_sentences) if ood_sentences is not None else DEFAULT_OOD_SINDHI_SENTENCES
    # StyleTTS2 Stage 2 expects OOD_texts.txt lines of the form: <ipa>|<ignored>
    with ood_path.open("w", encoding="utf-8", newline="\n") as f:
        for sent in ood_list:
            ipa = g2p.phonemize(sent)
            if ipa and not find_oov_symbols(ipa):
                f.write(f"{ipa}|{sent}\n")

    speaker_counts = Counter(spk for _, _, spk in entries)
    stats = {
        "total_clips": len(entries),
        "train_clips": len(train_entries),
        "val_clips": len(val_entries),
        "num_speakers": len(speaker_counts),
        "speaker_counts": dict(sorted(speaker_counts.items())),
        "train_list": str(train_path),
        "val_list": str(val_path),
        "ood_texts": str(ood_path),
    }
    with (out / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def prepare_from_ljspeech_csv(
    metadata_csv: str | Path,
    raw_wav_dir: str | Path,
    output_dir: str | Path,
    *,
    delimiter: str = "|",
    val_ratio: float = 0.05,
    min_duration_s: float = 0.8,
    max_duration_s: float = 12.0,
    custom_lexicon: str | Path | None = None,
) -> Dict[str, object]:
    """Prepare a local LJSpeech-style Perso-Arabic Sindhi dataset for StyleTTS2."""
    import soundfile as sf

    out = Path(output_dir)
    wav_out = out / "wavs"
    wav_out.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(raw_wav_dir)

    g2p = SindhiG2P(custom_lexicon=custom_lexicon)
    speaker_to_id: Dict[str, int] = {}
    entries: List[Tuple[str, str, int]] = []
    rejects: Counter[str] = Counter()
    total_sec = 0.0

    with Path(metadata_csv).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            parts = line.split(delimiter)
            if len(parts) < 2:
                rejects["bad_row"] += 1
                continue

            stem = parts[0].strip()
            text = parts[1].strip()
            spk_label = parts[2].strip() if len(parts) >= 3 else "spk0"

            wav_src = raw_dir / (stem if stem.endswith(".wav") else f"{stem}.wav")
            if not wav_src.exists():
                rejects["missing_wav"] += 1
                continue

            audio, sr = sf.read(wav_src, dtype="float32")
            cleaned, reason = clean_and_resample_audio(
                audio,
                sr,
                target_sr=TARGET_SR,
                min_duration_s=min_duration_s,
                max_duration_s=max_duration_s,
            )
            if cleaned is None:
                rejects[reason or "audio_rejected"] += 1
                continue

            ipa = g2p.phonemize(text)
            if not ipa or len(ipa) < 2 or find_oov_symbols(ipa):
                rejects["bad_ipa"] += 1
                continue

            if spk_label not in speaker_to_id:
                speaker_to_id[spk_label] = len(speaker_to_id)
            spk_id = speaker_to_id[spk_label]

            out_name = f"utt_{idx:06d}.wav"
            sf.write(wav_out / out_name, cleaned, TARGET_SR, subtype="PCM_16")
            entries.append((out_name, ipa, spk_id))
            total_sec += len(cleaned) / float(TARGET_SR)

    stats = write_styletts2_manifests(entries, out, val_ratio=val_ratio, g2p=g2p)
    stats["total_hours"] = round(total_sec / 3600.0, 3)
    stats["rejects"] = dict(rejects)
    stats["speaker_map"] = speaker_to_id
    with (out / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def prepare_from_rasa_and_csv(
    rasa_arrow_dir: str | Path,
    perso_arabic_csv: str | Path,
    output_dir: str | Path,
    *,
    prefer_devanagari_ipa: bool = True,
    val_ratio: float = 0.05,
    min_duration_s: float = 0.8,
    max_duration_s: float = 12.0,
    max_clips: int | None = None,
) -> Dict[str, object]:
    """Prepare AI4Bharat Rasa Sindhi + Perso-Arabic CSV into 24 kHz StyleTTS2 dataset.

    If Devanagari transcripts exist alongside Perso-Arabic transcripts, harvests a
    Perso-Arabic -> IPA pronunciation lexicon (`lexicon_rasa.json`) so unvoweled
    Perso-Arabic inference benefits from Devanagari's explicit short vowels.
    """
    import glob
    import pandas as pd
    import soundfile as sf
    from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

    out = Path(output_dir)
    wav_out = out / "wavs"
    wav_out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(perso_arabic_csv)
    pa_col = next(
        (c for c in ["sindhi_perso_arabic", "perso_arabic", "text_pa", "transcription"] if c in df.columns),
        None,
    )
    if pa_col is None:
        raise ValueError(f"Could not find Perso-Arabic text column in {list(df.columns)}")

    dev_col = next(
        (c for c in ["text", "devanagari", "sindhi_devanagari", "original_text"] if c in df.columns),
        None,
    )

    # Load Arrow / HF disk dataset
    arrow_path = Path(rasa_arrow_dir)
    if (arrow_path / "dataset_info.json").exists() or (arrow_path / "dataset_dict.json").exists():
        ds = load_from_disk(str(arrow_path))
    else:
        arrows = sorted(glob.glob(str(arrow_path / "*.arrow")))
        if not arrows:
            raise FileNotFoundError(f"No Hugging Face dataset or .arrow files in {arrow_path}")
        ds = concatenate_datasets([Dataset.from_file(f) for f in arrows])

    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else concatenate_datasets(list(ds.values()))

    # Match rows by filename if available
    if "filename" in ds.column_names and "filename" in df.columns:
        fn_to_idx = {fn: i for i, fn in enumerate(ds["filename"])}
        valid_rows = [
            (row_idx, fn_to_idx[fn])
            for row_idx, fn in enumerate(df["filename"].tolist())
            if fn in fn_to_idx
        ]
    else:
        n = min(len(df), len(ds))
        valid_rows = [(i, i) for i in range(n)]

    if max_clips is not None:
        valid_rows = valid_rows[:max_clips]

    # Harvest Perso-Arabic -> IPA lexicon if parallel Devanagari is available
    harvested_lex: Dict[str, str] = {}
    if dev_col is not None:
        pairs = [
            (str(df.iloc[r][pa_col]), str(df.iloc[r][dev_col]))
            for r, _ in valid_rows
            if pd.notna(df.iloc[r][pa_col]) and pd.notna(df.iloc[r][dev_col])
        ]
        harvested_lex = harvest_lexicon_from_parallel(pairs, min_count=1)
        with (out / "lexicon_rasa.json").open("w", encoding="utf-8") as f:
            json.dump(harvested_lex, f, ensure_ascii=False, indent=2)

    g2p = SindhiG2P(custom_lexicon=harvested_lex)

    # Detect speaker column from CSV or Arrow dataset
    spk_col_df = next((c for c in ["speaker_id", "speaker", "gender"] if c in df.columns), None)
    spk_col_ds = next((c for c in ["speaker_id", "speaker", "gender"] if c in ds.column_names), None)
    speaker_to_id: Dict[str, int] = {}

    entries: List[Tuple[str, str, int]] = []
    rejects: Counter[str] = Counter()
    total_sec = 0.0

    for out_idx, (df_idx, ds_idx) in enumerate(valid_rows):
        row_df = df.iloc[df_idx]
        row_ds = ds[ds_idx]

        pa_text = str(row_df[pa_col]) if pd.notna(row_df[pa_col]) else ""
        dev_text = str(row_df[dev_col]) if (dev_col and pd.notna(row_df[dev_col])) else ""
        if not pa_text.strip():
            rejects["empty_text"] += 1
            continue

        # Extract audio array + native sampling rate
        audio_obj = row_ds["audio"]
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])

        cleaned, reason = clean_and_resample_audio(
            arr,
            sr,
            target_sr=TARGET_SR,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
        )
        if cleaned is None:
            rejects[reason or "audio_rejected"] += 1
            continue

        # Generate IPA: use Devanagari-guided IPA when available (exact short vowels!)
        # else fall back to Perso-Arabic G2P enriched with the harvested lexicon.
        ipa = ""
        if prefer_devanagari_ipa and dev_text.strip():
            ipa = devanagari_to_ipa(dev_text)
        if not ipa or find_oov_symbols(ipa):
            ipa = g2p.phonemize(normalize_sindhi_text(pa_text))

        if not ipa or len(ipa) < 2 or find_oov_symbols(ipa):
            rejects["bad_ipa"] += 1
            continue

        if spk_col_df is not None:
            spk_label = str(row_df[spk_col_df])
        elif spk_col_ds is not None:
            spk_label = str(row_ds[spk_col_ds])
        else:
            spk_label = "rasa_spk0"

        if spk_label not in speaker_to_id:
            speaker_to_id[spk_label] = len(speaker_to_id)
        spk_id = speaker_to_id[spk_label]

        out_name = f"rasa_{out_idx:06d}.wav"
        sf.write(wav_out / out_name, cleaned, TARGET_SR, subtype="PCM_16")
        entries.append((out_name, ipa, spk_id))
        total_sec += len(cleaned) / float(TARGET_SR)

    stats = write_styletts2_manifests(entries, out, val_ratio=val_ratio, g2p=g2p)
    stats["total_hours"] = round(total_sec / 3600.0, 3)
    stats["rejects"] = dict(rejects)
    stats["speaker_map"] = speaker_to_id
    stats["harvested_lexicon_size"] = len(harvested_lex)
    with (out / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def prepare_from_rasa_full(
    rasa_arrow_dir: str | Path,
    output_dir: str | Path,
    *,
    parallel_perso_arabic_csv: str | Path | None = None,
    val_ratio: float = 0.03,
    min_duration_s: float = 0.8,
    max_duration_s: float = 13.5,
    max_clips_per_speaker: int | None = 6000,
) -> Dict[str, object]:
    """Prepare full Male + Female AI4Bharat Rasa Sindhi Arrow dataset for StyleTTS2.

    Uses exact Devanagari transcripts (which encode all short vowels + Sindhi implosives
    explicitly) to emit vowel-accurate IPA for training, while harvesting a Perso-Arabic
    -> IPA pronunciation lexicon from `parallel_perso_arabic_csv` for unvoweled
    Perso-Arabic inference.
    """
    import glob
    import pandas as pd
    import soundfile as sf
    from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

    out = Path(output_dir)
    wav_out = out / "wavs"
    wav_out.mkdir(parents=True, exist_ok=True)

    # 1. Harvest Perso-Arabic -> IPA lexicon from aligned CSV (e.g. rasa_sindhi_5k_perso_arabic.csv)
    harvested_lex: Dict[str, str] = {}
    if parallel_perso_arabic_csv is not None and Path(parallel_perso_arabic_csv).exists():
        df_pa = pd.read_csv(parallel_perso_arabic_csv)
        pa_col = next(
            (c for c in ["sindhi_perso_arabic", "perso_arabic", "text_perso_arabic"] if c in df_pa.columns),
            None,
        )
        dev_col = next(
            (c for c in ["text", "text_devanagari", "devanagari"] if c in df_pa.columns),
            None,
        )
        if pa_col and dev_col:
            pairs = [
                (str(r[pa_col]), str(r[dev_col]))
                for _, r in df_pa.iterrows()
                if pd.notna(r[pa_col]) and pd.notna(r[dev_col])
            ]
            harvested_lex = harvest_lexicon_from_parallel(pairs, min_count=1)
            with (out / "lexicon_rasa.json").open("w", encoding="utf-8") as f:
                json.dump(harvested_lex, f, ensure_ascii=False, indent=2)

    g2p = SindhiG2P(custom_lexicon=harvested_lex)

    # 2. Load Arrow shards (either DatasetDict/Dataset or individual .arrow files)
    arrow_path = Path(rasa_arrow_dir)
    if (arrow_path / "dataset_info.json").exists() or (arrow_path / "dataset_dict.json").exists():
        ds = load_from_disk(str(arrow_path))
    else:
        arrows = sorted(glob.glob(str(arrow_path / "*.arrow")))
        if not arrows:
            raise FileNotFoundError(f"No Hugging Face dataset or .arrow files in {arrow_path}")
        ds = concatenate_datasets([Dataset.from_file(f) for f in arrows])

    if isinstance(ds, DatasetDict):
        ds = ds["train"] if "train" in ds else concatenate_datasets(list(ds.values()))

    text_col = next((c for c in ["text", "devanagari", "transcription"] if c in ds.column_names), None)
    if text_col is None:
        raise ValueError(f"Could not find transcript column in {ds.column_names}")

    speaker_to_id: Dict[str, int] = {}
    spk_written: Counter[int] = Counter()
    style_counts: Counter[str] = Counter()
    entries: List[Tuple[str, str, int]] = []
    rejects: Counter[str] = Counter()
    total_sec = 0.0

    for idx in range(len(ds)):
        row = ds[idx]

        # Determine speaker (Male / Female)
        if "gender" in row and row["gender"]:
            spk_label = f"rasa_{str(row['gender']).strip().lower()}"
        elif "filename" in row and row["filename"]:
            fn = str(row["filename"])
            spk_label = "rasa_female" if fn.startswith("SND_F") else ("rasa_male" if fn.startswith("SND_M") else "rasa_spk0")
        else:
            spk_label = "rasa_spk0"

        if spk_label not in speaker_to_id:
            speaker_to_id[spk_label] = len(speaker_to_id)
        spk_id = speaker_to_id[spk_label]

        if max_clips_per_speaker is not None and spk_written[spk_id] >= max_clips_per_speaker:
            continue

        raw_text = str(row[text_col] or "").strip()
        if not raw_text:
            rejects["empty_text"] += 1
            continue

        # Convert Devanagari (or Perso-Arabic if already Perso-Arabic) -> StyleTTS2 IPA
        if any("\u0900" <= c <= "\u097F" for c in raw_text):
            ipa = devanagari_to_ipa(raw_text)
        else:
            ipa = g2p.phonemize(normalize_sindhi_text(raw_text))

        if not ipa or len(ipa) < 4 or find_oov_symbols(ipa):
            rejects["bad_ipa"] += 1
            continue

        audio_obj = row["audio"]
        if isinstance(audio_obj, dict) and "array" in audio_obj:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj["sampling_rate"])
        elif isinstance(audio_obj, dict) and audio_obj.get("bytes"):
            import io

            arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
        elif hasattr(audio_obj, "get_all_samples"):
            samples = audio_obj.get_all_samples()
            arr = samples.data.cpu().numpy().astype(np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            sr = int(samples.sample_rate)
        else:
            rejects["bad_audio_obj"] += 1
            continue

        cleaned, reason = clean_and_resample_audio(
            arr,
            sr,
            target_sr=TARGET_SR,
            min_duration_s=min_duration_s,
            max_duration_s=max_duration_s,
        )
        if cleaned is None:
            rejects[reason or "audio_rejected"] += 1
            continue

        out_name = f"rasa_{spk_id}_{spk_written[spk_id]:06d}.wav"
        sf.write(wav_out / out_name, cleaned, TARGET_SR, subtype="PCM_16")
        entries.append((out_name, ipa, spk_id))
        spk_written[spk_id] += 1
        if "style" in row and row["style"]:
            style_counts[str(row["style"])] += 1
        total_sec += len(cleaned) / float(TARGET_SR)

        if len(entries) % 500 == 0:
            print(
                f"  processed {len(entries)} clips ({total_sec / 3600.0:.2f} hrs) | speakers={dict(spk_written)}",
                flush=True,
            )

        if (
            max_clips_per_speaker is not None
            and len(speaker_to_id) >= 2
            and all(spk_written[s] >= max_clips_per_speaker for s in speaker_to_id.values())
        ):
            break

    stats = write_styletts2_manifests(entries, out, val_ratio=val_ratio, g2p=g2p)
    stats["total_hours"] = round(total_sec / 3600.0, 3)
    stats["rejects"] = dict(rejects)
    stats["speaker_map"] = speaker_to_id
    stats["style_counts"] = dict(style_counts)
    stats["harvested_lexicon_size"] = len(harvested_lex)
    with (out / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 24 kHz Sindhi dataset for StyleTTS2.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_lj = sub.add_parser("ljspeech", help="Prepare from metadata.csv + wav folder")
    p_lj.add_argument("--metadata", required=True)
    p_lj.add_argument("--wav-dir", required=True)
    p_lj.add_argument("--output-dir", required=True)
    p_lj.add_argument("--lexicon", default=None)

    p_rasa = sub.add_parser("rasa", help="Prepare from Rasa Arrow dataset + Perso-Arabic CSV")
    p_rasa.add_argument("--arrow-dir", required=True)
    p_rasa.add_argument("--csv", required=True)
    p_rasa.add_argument("--output-dir", required=True)
    p_rasa.add_argument("--max-clips", type=int, default=None)

    args = parser.parse_args()
    if args.mode == "ljspeech":
        stats = prepare_from_ljspeech_csv(
            args.metadata, args.wav_dir, args.output_dir, custom_lexicon=args.lexicon
        )
    else:
        stats = prepare_from_rasa_and_csv(
            args.arrow_dir, args.csv, args.output_dir, max_clips=args.max_clips
        )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
