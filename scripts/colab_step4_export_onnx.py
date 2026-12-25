"""Colab Step 4 (CPU or GPU, ~0 compute units):
Export trained StyleTTS2 Sindhi checkpoint to ONNX (GPU + CPU-only) with
pre-extracted speaker style vectors (.npy voicepacks, Kokoro-style) and
optional INT8 dynamic quantization for fast CPU inference.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "onnx", "onnxruntime", "soundfile", "librosa", "munch", "pyyaml", "einops", "transformers",
])

import torch
import torch.nn as nn

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive not mounted."

STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR)])
sys.path.insert(0, str(STYLETTS2_DIR))
sys.path.insert(0, "/content/sindhi-tts")

from models import build_model, load_ASR_models, load_F0_models
from munch import Munch
from Utils.PLBERT.util import load_plbert

from sindhi_tts.text.symbols import SYMBOLS, VOCAB_SIZE

RUN_DIR = DRIVE_ROOT / "sindhi_tts_runs" / "styletts2_v1"
EXPORT_DIR = DRIVE_ROOT / "sindhi_tts_release" / "sindhi-styletts2-onnx"
VOICES_DIR = EXPORT_DIR / "voices"
VOICES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Find best Stage 2 (or Stage 1) checkpoint
ckpts_2nd = sorted(RUN_DIR.glob("epoch_2nd_*.pth"))
ckpts_1st = sorted(RUN_DIR.glob("epoch_1st_*.pth"))
ckpt_path = ckpts_2nd[-1] if ckpts_2nd else (ckpts_1st[-1] if ckpts_1st else None)
assert ckpt_path is not None, f"No StyleTTS2 checkpoints found in {RUN_DIR}"
print(f"Exporting checkpoint: {ckpt_path}")

cfg_path = STYLETTS2_DIR / "Configs" / "config_sindhi_run.yml"
if not cfg_path.exists():
    cfg_path = Path("/content/sindhi-tts/configs/styletts2_sindhi.yml")
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

device = "cuda" if torch.cuda.is_available() else "cpu"

text_aligner = load_ASR_models(cfg["ASR_path"], cfg["ASR_config"])
pitch_extractor = load_F0_models(cfg["F0_path"])
plbert = load_plbert(cfg["PLBERT_dir"])

model_params = Munch.fromDict(cfg["model_params"])
model = build_model(model_params, text_aligner, pitch_extractor, plbert)

state = torch.load(str(ckpt_path), map_location="cpu")
params = state.get("net", state)
for key in model:
    if key in params:
        try:
            model[key].load_state_dict(params[key])
        except Exception:
            cleaned = {k.replace("module.", ""): v for k, v in params[key].items()}
            model[key].load_state_dict(cleaned, strict=False)
    model[key].eval().to(device)


class StyleTTS2OnnxWrapper(nn.Module):
    """Self-contained inference graph: (tokens, style_vec, speed) -> 24 kHz waveform.

    Accepts a pre-extracted 256-dim speaker style vector [acoustic_128 | prosody_128],
    eliminating diffusion overhead at CPU inference time while preserving 24 kHz quality.
    """

    def __init__(self, m) -> None:
        super().__init__()
        self.bert = m.bert
        self.bert_encoder = m.bert_encoder
        self.predictor = m.predictor
        self.text_encoder = m.text_encoder
        self.decoder = m.decoder

    def forward(
        self,
        tokens: torch.LongTensor,
        style: torch.FloatTensor,
        speed: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # tokens: [1, T], style: [1, 256], speed: [1]
        input_lengths = torch.full((tokens.shape[0],), tokens.shape[1], dtype=torch.long, device=tokens.device)
        text_mask = torch.zeros((tokens.shape[0], tokens.shape[1]), dtype=torch.bool, device=tokens.device)

        t_en = self.text_encoder(tokens, input_lengths, text_mask)
        bert_dur = self.bert(tokens, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)

        s_acoustic = style[:, :128]
        s_prosody = style[:, 128:]

        d = self.predictor.text_encoder(d_en, s_prosody, input_lengths, text_mask)
        x, _ = self.predictor.lstm(d)
        duration = self.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)

        # Build monotonic alignment matrix [T, total_frames]
        total_frames = pred_dur.sum()
        indices = torch.repeat_interleave(
            torch.arange(tokens.shape[1], device=tokens.device),
            pred_dur,
        )
        pred_aln_trg = torch.zeros((tokens.shape[1], total_frames), device=tokens.device)
        pred_aln_trg[indices, torch.arange(total_frames, device=tokens.device)] = 1.0
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = self.predictor.F0Ntrain(en, s_prosody)
        asr = t_en @ pred_aln_trg
        out = self.decoder(asr, F0_pred, N_pred, s_acoustic)
        return out.squeeze()


wrapper = StyleTTS2OnnxWrapper(model).eval().to("cpu")

dummy_tokens = torch.tensor([[0, 45, 52, 60, 16, 45, 52, 0]], dtype=torch.long)
dummy_style = torch.zeros((1, 256), dtype=torch.float32)
dummy_speed = torch.tensor([1.0], dtype=torch.float32)

onnx_fp32_path = EXPORT_DIR / "sindhi_styletts2.onnx"
print(f"Exporting FP32 ONNX graph to {onnx_fp32_path} ...")
torch.onnx.export(
    wrapper,
    (dummy_tokens, dummy_style, dummy_speed),
    str(onnx_fp32_path),
    input_names=["tokens", "style", "speed"],
    output_names=["audio"],
    dynamic_axes={
        "tokens": {1: "num_tokens"},
        "audio": {0: "num_samples"},
    },
    opset_version=17,
    do_constant_folding=True,
)

# Quantize dynamic INT8 variant for lightweight CPU-only deployment
try:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_int8_path = EXPORT_DIR / "sindhi_styletts2_int8.onnx"
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QUInt8,
    )
    print(f"Exported INT8 CPU ONNX model: {onnx_int8_path}")
except Exception as exc:
    print(f"INT8 quantization skipped ({exc}); FP32 ONNX works on both GPU and CPU.")

# Extract average speaker style vectors from validation WAVs
import librosa
import soundfile as sf
import torchaudio

mel_transform = torchaudio.transforms.MelSpectrogram(
    n_mels=80, n_fft=2048, win_length=1200, hop_length=300
).to(device)

val_list_path = Path("/content/sindhi_tts_data/val_list.txt")
wav_root = Path("/content/sindhi_tts_data/wavs")
spk_styles: dict[str, list[np.ndarray]] = {}

if val_list_path.exists():
    for line in val_list_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3:
            continue
        wav_file = wav_root / parts[0]
        spk_id = parts[2]
        if not wav_file.exists():
            continue
        if len(spk_styles.get(spk_id, [])) >= 15:
            continue
        wave, sr = sf.read(str(wav_file), dtype="float32")
        if sr != 24000:
            wave = librosa.resample(wave, orig_sr=sr, target_sr=24000)
        wav_t = torch.from_numpy(wave).float().to(device)
        mel = mel_transform(wav_t)
        mel = (torch.log(1e-5 + mel.unsqueeze(0)) - (-4.0)) / 4.0
        with torch.no_grad():
            ref_s = model.style_encoder(mel.unsqueeze(1))
            ref_p = model.predictor_encoder(mel.unsqueeze(1))
            vec = torch.cat([ref_s, ref_p], dim=1).squeeze(0).cpu().numpy().astype(np.float32)
        spk_styles.setdefault(spk_id, []).append(vec)

voices_meta = {}
for spk_id, vecs in spk_styles.items():
    avg_vec = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    vname = f"speaker_{spk_id}"
    np.save(VOICES_DIR / f"{vname}.npy", avg_vec)
    voices_meta[vname] = f"voices/{vname}.npy"
    print(f"Saved voice embedding: {vname} (averaged from {len(vecs)} validation clips)")

# Copy harvested lexicon if available
lex_src = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2" / "lexicon_rasa.json"
if lex_src.exists():
    shutil.copy2(lex_src, EXPORT_DIR / "lexicon.json")

export_config = {
    "model_name": "sindhi-styletts2",
    "sample_rate": 24000,
    "vocab_size": VOCAB_SIZE,
    "symbols": SYMBOLS,
    "onnx_fp32": "sindhi_styletts2.onnx",
    "onnx_int8": "sindhi_styletts2_int8.onnx" if (EXPORT_DIR / "sindhi_styletts2_int8.onnx").exists() else None,
    "lexicon": "lexicon.json" if (EXPORT_DIR / "lexicon.json").exists() else None,
    "voices": voices_meta,
    "default_voice": next(iter(voices_meta.keys()), None),
}
(EXPORT_DIR / "config.json").write_text(json.dumps(export_config, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"=== ONNX Release Bundle Ready at {EXPORT_DIR} ===")
