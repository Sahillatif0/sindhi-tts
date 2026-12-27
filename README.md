# Sindhi TTS — StyleTTS2 (Perso-Arabic, ONNX) 🔊

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Hugging%20Face-sindhi--tts-blue)](https://huggingface.co/sahillatif0/sindhi-tts)
[![ONNX FP32](https://img.shields.io/badge/ONNX-FP32%20(330%20MB)-green)](https://huggingface.co/sahillatif0/sindhi-tts/blob/main/sindhi_styletts2.onnx)
[![ONNX INT8](https://img.shields.io/badge/ONNX-INT8%20CPU%20(144.5%20MB)-brightgreen)](https://huggingface.co/sahillatif0/sindhi-tts/blob/main/sindhi_styletts2_int8.onnx)
[![Companion ASR](https://img.shields.io/badge/Companion%20STT-sindhi--asr-0071e3)](https://github.com/Sahillatif0/sindhi-asr)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg)](https://www.apache.org/licenses/LICENSE-2.0)

> **Open-source Sindhi Text-to-Speech (TTS — سنڌي لکڻي کان آواز)** built with **StyleTTS2** (HiFi-GAN 24 kHz) for **Perso-Arabic Sindhi (`سنڌي`)**, exported to **ONNX** for fast **GPU** and **CPU-only** local inference with **zero PyTorch dependency at inference time**.
>
> Trained on **12,000 studio-grade clips (~18 hours)** from `ai4bharat/Rasa` (Male + Female voices), using a custom **Sindhi AuxiliaryASR aligner** (`90.58%` acc, `0.0155` CTC loss), a locked **178-token IPA vocabulary** covering all **52 Perso-Arabic Sindhi letters** (implosives `ٻ ڄ ڏ ڳ`, retroflexes `ٽ ٺ ڊ ڍ ڻ ڙ`, aspirates `ڀ ٿ ڇ ڌ ڦ ک` + digraphs), and an **8,158-word harvested Perso-Arabic → IPA lexicon**.

---

## Pretrained Models on Hugging Face

| Repository / File | Format | Size | All-time downloads | Best For |
| :--- | :--- | ---: | ---: | :--- |
| [**`sahillatif0/sindhi-tts`**](https://huggingface.co/sahillatif0/sindhi-tts) | ONNX `FP32` (`sindhi_styletts2.onnx`) | 330 MB | [![All-time downloads for sahillatif0/sindhi-tts](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fsahillatif0%2Fsindhi-tts%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=downloads&color=blue)](https://huggingface.co/sahillatif0/sindhi-tts) | GPU (`CUDA` / `DirectML` / `CoreML`) & best-quality CPU |
| [**`sahillatif0/sindhi-tts`**](https://huggingface.co/sahillatif0/sindhi-tts/blob/main/sindhi_styletts2_int8.onnx) | ONNX `INT8` (`sindhi_styletts2_int8.onnx`) | **144.5 MB** | — | Fast CPU-only local deployments (zero PyTorch) |

Also included in the bundle: `voices/sindhi_female.npy`, `voices/sindhi_male.npy`, `lexicon.json` (8,158 entries), and `config.json`.

---

## Quickstart

### Option 1: Download & Synthesize in Python (Recommended)

```bash
pip install huggingface_hub onnxruntime soundfile numpy
huggingface-cli download sahillatif0/sindhi-tts --local-dir models/sindhi-styletts2-onnx
```

```python
import soundfile as sf
from sindhi_tts.inference.onnx_engine import SindhiTTSOnnx

engine = SindhiTTSOnnx("models/sindhi-styletts2-onnx", device="auto")  # CUDA / DirectML / CoreML / CPU
wav, sr = engine.synthesize(
    "السلام عليڪم، منهنجو نالو سنڌي آواز آهي.",
    voice="sindhi_female",  # or "sindhi_male"
)
sf.write("output.wav", wav, sr)
```

### Option 2: CLI

```bash
sindhi-tts speak "السلام عليڪم، منهنجو نالو سنڌي آواز آهي." --voice sindhi_male --out output.wav
sindhi-tts phonemize "ٻار ڳوٺ ۾ ڏاڍو خوش آهن."
```

### Option 3: Local RTL Gradio Web UI (CPU / GPU)

```bash
pip install gradio onnxruntime soundfile numpy
python app.py
```

### Option 4: OpenAI-Compatible FastAPI Server (`/v1/audio/speech`)

```bash
pip install fastapi uvicorn onnxruntime soundfile numpy
uvicorn sindhi_tts.server:app --host 0.0.0.0 --port 8000
```

---

## Training & Validation Summary

Trained from `yl4579/StyleTTS2-LibriTTS` (`epochs_2nd_00020.pth`, HiFi-GAN 24 kHz) while preserving our custom **Sindhi AuxiliaryASR text aligner**:

| Epoch | Val Mel | Val Dur | Val F0 | Notes |
| :---: | :---: | :---: | :---: | :--- |
| **1** | `0.277` | `0.690` | `1.647` | Warm-start baseline |
| **2 (Shipped)** | **`0.261`** | `0.633` | **`1.546`** | **Best pronunciation by human listening test** |
| **3** | `0.274` | `0.608` | `1.653` | Style Diffusion enabled (`diff_epoch=2`) |
| **4** | `0.286` | `0.602` | `1.835` | WavLM joint adversarial (`joint_epoch=4`) |
| **5** | `0.288` | **`0.590`** | `1.827` | Best duration loss |
| **6** | `0.301` | `0.600` | `1.834` | Final epoch |

- **ONNX CPU Parity:** Byte-for-byte duration parity between PyTorch and ONNX Runtime CPU (`RTF=1.45x` Male / `1.74x` Female on Colab CPU).
- **Pronunciation Fixes:** Short-vowel (`pesh/zer/zabar`) refinements are applied directly in `lexicon.json` — zero retraining required.

---

## Repository Structure

```text
sindhi-tts/
├── sindhi_tts/
│   ├── text/                   # 52-letter normalizer, numbers, 178-token IPA G2P & lexicon
│   ├── data/                   # 24 kHz audio prep & StyleTTS2 manifest builders
│   └── inference/              # ONNX Runtime engine (CUDA / DirectML / CoreML / CPU)
├── configs/
│   └── styletts2_sindhi.yml    # HiFi-GAN 24 kHz warm-started training config
├── scripts/
│   ├── colab_step1_prep_dataset.py
│   ├── colab_step2_train_aligner.py
│   ├── colab_step3_train_styletts2.py
│   ├── colab_step4_export_onnx.py
│   ├── colab_compare_epochs.py
│   ├── build_reel.py
│   └── publish_hf.py
├── tests/                      # 21 unit tests (frontend, G2P, data prep, CLI, server)
├── app.py                      # Local RTL Perso-Arabic Gradio UI
└── sindhi_tts/server.py        # OpenAI-compatible FastAPI server
```

---

## Companion Project

Pair with [**`Sahillatif0/sindhi-asr`**](https://github.com/Sahillatif0/sindhi-asr) (Whisper Medium fine-tuned for Perso-Arabic Sindhi STT) for a complete open-source local **Sindhi Voice AI stack (STT ↔ TTS)**.

---

## Citation & License

Released under **Apache-2.0**.

```bibtex
@misc{sahil2026sindhistyletts2,
  author       = {Sahil Latif},
  title        = {Sindhi StyleTTS2: Open-Source Perso-Arabic Sindhi Text-to-Speech (ONNX)},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/sahillatif0/sindhi-tts}}
}
```
