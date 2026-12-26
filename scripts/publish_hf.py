"""Publish exported Perso-Arabic Sindhi StyleTTS2 ONNX bundle to Hugging Face Hub.

Usage:
    python scripts/publish_hf.py \
        --model-dir ./models/sindhi-styletts2-onnx \
        --repo-id Sahillatif0/sindhi-tts-styletts2-onnx \
        --private
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_CARD_TEMPLATE = """---
language:
  - sd
license: mit
tags:
  - text-to-speech
  - tts
  - sindhi
  - perso-arabic
  - styletts2
  - onnx
  - onnxruntime
pipeline_tag: text-to-speech
---

# Sindhi TTS (Perso-Arabic StyleTTS2 ONNX)

Open-source **Perso-Arabic Sindhi (سنڌي)** Text-to-Speech trained with **StyleTTS2 (24 kHz HiFi-GAN)**
on studio-grade Sindhi speech (`ai4bharat/Rasa`) and exported to **ONNX Runtime** for fast inference
on both **GPU** (`CUDA` / `DirectML` / `CoreML`) and **CPU-only** devices.

## Model Highlights
- **Voices:** {voices_str}
- **Sample Rate:** {sample_rate} Hz mono PCM16 WAV
- **Checkpoint:** `{checkpoint}`
- **Lexicon:** Includes harvested Perso-Arabic → IPA pronunciation lexicon (`lexicon.json`) covering
  short vowels, all 4 Sindhi implosives (`ٻ ڄ ڏ ڳ`), retroflexes (`ٽ ٺ ڊ ڍ ڻ ڙ`), and aspirates (`ڀ ٿ ڇ ڌ ڦ ک`).
- **Runtime:** Single ONNX model runs with zero PyTorch dependency at inference time.

## Quick Usage

```bash
pip install git+https://github.com/Sahillatif0/sindhi-tts.git
pip install onnxruntime soundfile   # or onnxruntime-gpu for CUDA

sindhi-tts speak "سلام، توهان ڪيئن آهيو؟" \\
  --model-dir ./sindhi-styletts2-onnx \\
  --voice sindhi_female \\
  --out greeting.wav
```

## Companion Project
- Perso-Arabic Sindhi ASR: [`Sahillatif0/sindhi-asr`](https://github.com/Sahillatif0/sindhi-asr)
"""


def build_model_card(model_dir: Path) -> str:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    voices = list((cfg.get("voices") or {}).keys())
    return MODEL_CARD_TEMPLATE.format(
        voices_str=", ".join(f"`{v}`" for v in voices) or "`default`",
        sample_rate=cfg.get("sample_rate", 24000),
        checkpoint=cfg.get("checkpoint", "styletts2"),
    )


def publish(
    model_dir: str | Path,
    repo_id: str,
    *,
    private: bool = False,
    samples_dir: str | Path | None = None,
) -> str:
    from huggingface_hub import HfApi

    src = Path(model_dir)
    if not (src / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in {src}")

    readme_path = src / "README.md"
    readme_path.write_text(build_model_card(src), encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Perso-Arabic Sindhi StyleTTS2 ONNX release bundle",
    )

    if samples_dir and Path(samples_dir).exists():
        api.upload_folder(
            folder_path=str(samples_dir),
            path_in_repo="samples",
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=["*.wav"],
            commit_message="Upload 24 kHz Perso-Arabic Sindhi evaluation samples",
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"Published cleanly -> {url}")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish Sindhi StyleTTS2 ONNX bundle to Hugging Face Hub")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--samples-dir", default=None)
    args = parser.parse_args()
    publish(args.model_dir, args.repo_id, private=args.private, samples_dir=args.samples_dir)


if __name__ == "__main__":
    main()
