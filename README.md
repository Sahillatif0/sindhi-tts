<img src="assets/icon.svg" width="64" height="64" alt="">

# sindhi-tts

Open-source local **Perso-Arabic Sindhi (سنڌي)** Text-to-Speech powered by **StyleTTS2** with **ONNX Runtime** deployment (fast on **GPU** via CUDA/DirectML/CoreML and real-time on **CPU-only** with pre-extracted speaker style vectors + INT8 quantization).

Built as the companion TTS project to [`Sahillatif0/sindhi-asr`](https://github.com/Sahillatif0/sindhi-asr), reusing the Perso-Arabic Rasa Sindhi studio dataset and expanding it with Devanagari-guided short-vowel lexicon harvesting.

## Architecture Highlights

- **Locked 178-token StyleTTS2 IPA Vocabulary** (`sindhi_tts/text/symbols.py`): 100% index-compatible with pretrained StyleTTS2 checkpoints for fast transfer learning while preserving all Sindhi implosives (`ٻ ɓ`, `ڄ ʄ`, `ڏ ɗ`, `ڳ ɠ`), retroflexes (`ٽ ʈ`, `ٺ ʈʰ`, `ڊ ɖ`, `ڍ ɖʱ`, `ڻ ɳ`, `ڙ ɽ`), aspirates, and vowel nasalization (`ɴ`).
- **Perso-Arabic Sindhi Text Frontend** (`sindhi_tts/text/`):
  - Canonical 52-letter Unicode normalizer (strictly preserves `ڪ` `/k/` distinct from `ک` `/kʰ/`).
  - South Asian Sindhi number & percentage expander (`2026` → `ٻه هزار ڇويهه`, `100%` → `هڪ سو سيڪڙو`).
  - Hybrid lexicon + contextual rule-based Perso-Arabic G2P that honors explicit diacritics (اِعراب).
  - Parallel Devanagari → IPA G2P (`devanagari_g2p.py`) to harvest an accurate Perso-Arabic pronunciation lexicon directly from aligned Rasa transcripts.
- **24 kHz Dataset Prep Pipeline** (`sindhi_tts/data/`): Resamples, trims silence with margin, peak-normalizes, filters bad clips, and writes exact StyleTTS2 `train_list.txt`, `val_list.txt`, and `OOD_texts.txt`.
- **Colab Pro + OCI `colab-cli` Pipeline** (`scripts/`): Drive-checkpointed training stages with automatic session termination on exit to protect Colab compute units.
- **Local GPU + CPU ONNX Engine** (`sindhi_tts/inference/`): Auto-selects CUDA / DirectML / CoreML or multi-threaded CPU (FP32 / INT8) with zero PyTorch dependency at inference time.

## Quick Start (Local)

```bash
pip install -e ".[dev]"
pytest -v

# Verify locked 178-token Sindhi IPA vocabulary
python -m sindhi_tts.cli verify-vocab

# Normalize & phonemize Perso-Arabic Sindhi text
python -m sindhi_tts.cli normalize "سلام، سنڌي 2026 ۾ 100% ڪامياب آهي۔"
python -m sindhi_tts.cli phonemize "سلام، توهان ڪيئن آهيو؟"

# Synthesize speech once ONNX model bundle is exported
python -m sindhi_tts.cli speak "سلام، توهان ڪيئن آهيو؟" \
  --model-dir ./models/sindhi-styletts2-onnx \
  --out hello.wav \
  --device auto

# Launch local RTL Gradio Web UI (GPU or CPU-only)
SINDHI_TTS_MODEL_DIR=./models/sindhi-styletts2-onnx python app.py

# Launch local OpenAI-compatible FastAPI TTS server (/v1/audio/speech)
SINDHI_TTS_MODEL_DIR=./models/sindhi-styletts2-onnx uvicorn sindhi_tts.server:app --port 8000
```

## Publish to Hugging Face Hub

```bash
python scripts/publish_hf.py \
  --model-dir ./models/sindhi-styletts2-onnx \
  --repo-id Sahillatif0/sindhi-tts-styletts2-onnx \
  --samples-dir ./outputs/eval_epoch2
```

## Training on Colab Pro via OCI (`colab-cli`)

On `colab-cli-instance`, clone this private repo and run each stage in order (each command automatically stops its Colab session on exit):

```bash
./scripts/oci_run_pipeline.sh prep     # CPU (~0 units): prepare 24 kHz Rasa dataset + lexicon
./scripts/oci_run_pipeline.sh aligner  # L4 GPU (~5-10 units): fine-tune AuxiliaryASR text aligner
./scripts/oci_run_pipeline.sh train    # L4 GPU (~50-80 units): StyleTTS2 Stage 1 + Stage 2
./scripts/oci_run_pipeline.sh export   # CPU (~0 units): export FP32 + INT8 ONNX + voicepacks
```
