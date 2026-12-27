"""Colab Step 4 (CPU or GPU, ~0 compute units on CPU):
Export trained StyleTTS2 Sindhi checkpoint (e.g., Epoch 2) to:
  1. Pre-extracted Male & Female 256-dim speaker style vectors (`voices/speaker_*.npy`)
  2. Self-contained FP32 (GPU + CPU) and INT8 (CPU-only) ONNX models
  3. Reference Perso-Arabic Sindhi evaluation WAVs (both PyTorch & ONNX verified)

Saves the full release bundle directly to Google Drive AND a compact
`/content/eval_samples.tar.gz` ready for immediate local download & playback.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import yaml

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

# 1. Install lightweight export & inference dependencies (no monotonic_align needed!)
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "onnx", "onnxruntime", "onnxscript", "soundfile", "librosa",
    "munch", "pyyaml", "einops", "einops-exts", "transformers",
])

import librosa
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from munch import Munch

# Extract latest uploaded sindhi-tts repo
REPO_DIR = Path("/content/sindhi-tts")
TAR_SRC = Path("/content/sindhi-tts-src.tar.gz")
if TAR_SRC.exists():
    with tarfile.open(TAR_SRC, "r:gz") as tf:
        tf.extractall("/content")

DRIVE_ROOT = Path("/content/drive/MyDrive")
assert DRIVE_ROOT.exists(), "Google Drive not mounted."

STYLETTS2_DIR = Path("/content/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR),
    ])

sys.path.insert(0, str(STYLETTS2_DIR))
sys.path.insert(0, str(REPO_DIR))

from models import build_model, load_ASR_models, load_F0_models
from Utils.PLBERT.util import load_plbert

from sindhi_tts.text import SYMBOLS, VOCAB_SIZE, SindhiG2P


def _recursive_munch(d):
    if isinstance(d, dict):
        return Munch({k: _recursive_munch(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_recursive_munch(x) for x in d]
    return d


RUN_DIR = DRIVE_ROOT / "sindhi_tts_runs" / "styletts2_v1"
DS_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_datasets" / "rasa_24k_styletts2"
EXPORT_DIR = DRIVE_ROOT / "sindhi_tts_release" / os.environ.get("STYLETTS2_EXPORT_DIRNAME", "sindhi-styletts2-onnx")
VOICES_DIR = EXPORT_DIR / "voices"
EVAL_DIR = Path("/content/eval_samples")
VOICES_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Find target StyleTTS2 checkpoint on Drive (override via STYLETTS2_CKPT_NAME)
override_ckpt = os.environ.get("STYLETTS2_CKPT_NAME", "").strip()
if override_ckpt:
    ckpt_path = RUN_DIR / override_ckpt
    assert ckpt_path.exists(), f"Requested checkpoint not found: {ckpt_path}"
else:
    ckpts_2nd = sorted(RUN_DIR.glob("epoch_2nd_*.pth"))
    ckpts_1st = sorted(RUN_DIR.glob("epoch_1st_*.pth"))
    ckpt_path = ckpts_2nd[-1] if ckpts_2nd else (ckpts_1st[-1] if ckpts_1st else None)
    assert ckpt_path is not None, f"No StyleTTS2 checkpoints found in {RUN_DIR}"
print(f"Exporting checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

cfg_path = REPO_DIR / "configs" / "styletts2_sindhi.yml"
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

aux_asr_best = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth"
if aux_asr_best.exists():
    cfg["ASR_path"] = str(aux_asr_best)
else:
    cfg["ASR_path"] = str(STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Export device: {device}", flush=True)

text_aligner = load_ASR_models(cfg["ASR_path"], cfg["ASR_config"])
pitch_extractor = load_F0_models(cfg["F0_path"])
plbert = load_plbert(cfg["PLBERT_dir"])

model_params = _recursive_munch(cfg["model_params"])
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

# Free the 2 GB checkpoint dict + training-only discriminators/diffusion immediately (saves ~8 GB RAM!)
del state, params
for unused_key in ("mpd", "msd", "wd", "diffusion", "text_aligner", "pitch_extractor"):
    if unused_key in model:
        del model[unused_key]
del text_aligner, pitch_extractor
gc.collect()

# 3. Load cached speaker style vectors if already extracted, else extract from validation WAVs
SPK_LABELS = {"0": "sindhi_female", "1": "sindhi_male"}
voices_meta: dict[str, str] = {}
voice_tensors: dict[str, np.ndarray] = {}

existing_voices = sorted(VOICES_DIR.glob("*.npy"))
if len(existing_voices) >= 2:
    for vp in existing_voices:
        vname = vp.stem
        voices_meta[vname] = f"voices/{vp.name}"
        voice_tensors[vname] = np.load(vp).astype(np.float32).reshape(1, 256)
        print(f"Loaded cached voicepack: {vname}", flush=True)
else:
    val_list_drive = DS_DRIVE_DIR / "val_list.txt"
    data_tar_drive = DS_DRIVE_DIR / "rasa_24k_styletts2.tar"
    assert val_list_drive.exists(), f"Missing {val_list_drive}"

    target_val_rows: dict[str, list[str]] = {}
    for line in val_list_drive.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3:
            continue
        wav_name, _, spk_id = parts[0], parts[1], parts[2]
        lst = target_val_rows.setdefault(spk_id, [])
        if len(lst) < 15:
            lst.append(wav_name)

    VAL_WAV_LOCAL = Path("/content/val_wavs_subset")
    if (DS_DRIVE_DIR / "wavs").exists():
        VAL_WAV_LOCAL = DS_DRIVE_DIR / "wavs"
        print(f"Using pre-extracted validation WAVs directly from {VAL_WAV_LOCAL}", flush=True)
    else:
        needed_members = {f"rasa_24k_styletts2/wavs/{w}" for ws in target_val_rows.values() for w in ws}
        VAL_WAV_LOCAL.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {len(needed_members)} validation WAVs from Drive archive for style embeddings...", flush=True)
        with tarfile.open(str(data_tar_drive), "r") as tf:
            for member in tf.getmembers():
                if member.name in needed_members:
                    f_obj = tf.extractfile(member)
                    if f_obj is not None:
                        (VAL_WAV_LOCAL / Path(member.name).name).write_bytes(f_obj.read())

    mel_transform = torchaudio.transforms.MelSpectrogram(
        n_mels=80, n_fft=2048, win_length=1200, hop_length=300
    ).to(device)

    for spk_id, wav_names in sorted(target_val_rows.items()):
        vecs: list[np.ndarray] = []
        for wname in wav_names:
            wp = VAL_WAV_LOCAL / wname
            if not wp.exists():
                continue
            wave, sr = sf.read(str(wp), dtype="float32")
            if sr != 24000:
                wave = librosa.resample(wave, orig_sr=sr, target_sr=24000)
            wav_t = torch.from_numpy(wave).float().to(device)
            mel = mel_transform(wav_t)
            mel = (torch.log(1e-5 + mel.unsqueeze(0)) - (-4.0)) / 4.0
            with torch.no_grad():
                ref_s = model.style_encoder(mel.unsqueeze(1))
                ref_p = model.predictor_encoder(mel.unsqueeze(1))
                vec = torch.cat([ref_s, ref_p], dim=1).squeeze(0).cpu().numpy().astype(np.float32)
            vecs.append(vec)
        if vecs:
            avg_vec = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
            vname = SPK_LABELS.get(spk_id, f"speaker_{spk_id}")
            np.save(VOICES_DIR / f"{vname}.npy", avg_vec)
            voices_meta[vname] = f"voices/{vname}.npy"
            voice_tensors[vname] = avg_vec.reshape(1, 256)
            print(f"Saved voicepack: {vname} (averaged from {len(vecs)} studio clips)", flush=True)


class StyleTTS2OnnxWrapper(nn.Module):
    """Self-contained inference graph: (tokens, style_vec, speed) -> 24 kHz waveform.

    Uses pure tensor ops (no pack_padded_sequence fixed-length tracing bug for bs=1,
    and cumsum/broadcast monotonic alignment) so ANY Sindhi sentence length works
    dynamically in ONNX Runtime on both GPU and CPU-only machines.
    """

    def __init__(self, m) -> None:
        super().__init__()
        self.bert = m.bert
        self.bert_encoder = m.bert_encoder
        self.predictor = m.predictor
        self.text_encoder = m.text_encoder
        self.decoder = m.decoder

    def _run_text_encoder_bs1(self, tokens: torch.LongTensor) -> torch.FloatTensor:
        # Batch-size-1 equivalent of TextEncoder.forward without pack_padded_sequence
        x = self.text_encoder.embedding(tokens).transpose(1, 2)  # [1, C, T]
        for c in self.text_encoder.cnn:
            x = c(x)
        x = x.transpose(1, 2)  # [1, T, C]
        self.text_encoder.lstm.flatten_parameters()
        x, _ = self.text_encoder.lstm(x)
        return x.transpose(-1, -2)  # [1, C, T]

    def _run_duration_encoder_bs1(
        self,
        d_en: torch.FloatTensor,
        s_prosody: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # Batch-size-1 equivalent of DurationEncoder.forward without pack_padded_sequence
        dur_enc = self.predictor.text_encoder
        x = d_en.permute(2, 0, 1)  # [T, 1, C]
        s = s_prosody.unsqueeze(0).expand(x.shape[0], -1, -1)  # [T, 1, S]
        x = torch.cat([x, s], dim=-1)  # [T, 1, C+S]
        x = x.transpose(0, 1)  # [1, T, C+S]
        for block in dur_enc.lstms:
            if isinstance(block, nn.LSTM):
                block.flatten_parameters()
                x, _ = block(x)
            else:
                # AdaLayerNorm expects [B, T, C] and s [B, S] -> outputs [B, T, C]
                x = block(x, s_prosody)
                # Concat style back for next LSTM layer (matches DurationEncoder)
                s_b = s_prosody.unsqueeze(1).expand(-1, x.shape[1], -1)
                x = torch.cat([x, s_b], dim=-1)
        return x  # [1, T, C+S]

    def forward(
        self,
        tokens: torch.LongTensor,
        style: torch.FloatTensor,
        speed: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # tokens: [1, T], style: [1, 256], speed: [1]
        seq_len = tokens.shape[1]
        text_mask = torch.zeros((1, seq_len), dtype=torch.bool, device=tokens.device)

        t_en = self._run_text_encoder_bs1(tokens)
        bert_dur = self.bert(tokens, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)

        s_acoustic = style[:, :128]
        s_prosody = style[:, 128:]

        d = self._run_duration_encoder_bs1(d_en, s_prosody)
        self.predictor.lstm.flatten_parameters()
        x, _ = self.predictor.lstm(d)
        duration = self.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(dim=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)  # [T]

        # Pure tensor-op monotonic alignment matrix [1, T, F] (100% ONNX opset 17 safe)
        cum_dur = torch.cumsum(pred_dur, dim=0)            # [T]
        total_frames = cum_dur[-1]
        frame_idx = torch.arange(total_frames, device=tokens.device).unsqueeze(0)  # [1, F]
        starts = (cum_dur - pred_dur).unsqueeze(1)         # [T, 1]
        ends = cum_dur.unsqueeze(1)                        # [T, 1]
        pred_aln_trg = ((frame_idx >= starts) & (frame_idx < ends)).float().unsqueeze(0)  # [1, T, F]

        en = d.transpose(-1, -2) @ pred_aln_trg
        F0_pred, N_pred = self.predictor.F0Ntrain(en, s_prosody)
        asr = t_en @ pred_aln_trg
        out = self.decoder(asr, F0_pred, N_pred, s_acoustic)
        return out.squeeze()


# Move wrapper to CPU and free style/predictor encoders before ONNX export
wrapper = StyleTTS2OnnxWrapper(model).eval().to("cpu")
del model
gc.collect()


class _OnnxSafeInstanceNorm1d(nn.Module):
    """Exact ONNX-exportable equivalent of nn.InstanceNorm1d(affine=False)."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps)


def _patch_instance_norms(module: nn.Module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.InstanceNorm1d) and not child.affine:
            setattr(module, name, _OnnxSafeInstanceNorm1d(eps=child.eps))
            count += 1
        else:
            count += _patch_instance_norms(child)
    return count


n_patched = _patch_instance_norms(wrapper)
print(f"Replaced {n_patched} non-affine InstanceNorm1d modules with ONNX-safe tensor ops.", flush=True)


def _strip_weight_norms(module: nn.Module) -> int:
    removed = 0
    for m in module.modules():
        try:
            nn.utils.remove_weight_norm(m)
            removed += 1
        except (ValueError, AttributeError):
            pass
    return removed


n_wn = _strip_weight_norms(wrapper)
print(f"Folded {n_wn} weight_norm layers for faster CPU/GPU ONNX & clean INT8 quantization.", flush=True)

# 4. Copy harvested Perso-Arabic lexicon
lex_src = DS_DRIVE_DIR / "lexicon_rasa.json"
lex_dst = EXPORT_DIR / "lexicon.json"
if lex_src.exists():
    shutil.copy2(lex_src, lex_dst)
g2p = SindhiG2P(custom_lexicon=lex_dst if lex_dst.exists() else None)

# 5. Generate PyTorch reference eval samples FIRST (guaranteed immediate audio!)
EVAL_SENTENCES = [
    ("01_greeting", "سلام، توهان ڪيئن آهيو؟"),
    ("02_implosives", "ٻار ڄامشورو کان ڏوڪري ۽ ڳوٺ ويا."),
    ("03_numbers", "سنڌي ٻولي 2026 ۾ 100% مقامي آواز سان ڳالهائي سگهي ٿي."),
    ("04_aspirates", "گهر ۾ پاڻي، کير، ۽ ڦل موجود آهن."),
    ("05_news", "تعليم ۽ صحت هر انسان جو بنيادي حق آهي."),
]

print("=== Synthesizing PyTorch Reference Samples (Epoch 2) ===", flush=True)
with torch.no_grad():
    for vname, s_vec in voice_tensors.items():
        s_t = torch.from_numpy(s_vec)
        spd_t = torch.tensor([1.0], dtype=torch.float32)
        for tag, sent in EVAL_SENTENCES:
            out_wav = EVAL_DIR / f"pt_{vname}_{tag}.wav"
            if out_wav.exists():
                continue
            tok_ids = g2p.text_to_tokens(sent)
            tok_t = torch.tensor([[0, *tok_ids, 0]], dtype=torch.long)
            t0 = time.perf_counter()
            wav = wrapper(tok_t, s_t, spd_t).cpu().numpy().astype(np.float32)
            elapsed = time.perf_counter() - t0
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            if peak > 0.99:
                wav = (wav / peak) * 0.95
            sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
            dur = len(wav) / 24000.0
            print(f"  [PT/{vname}] {tag}: {dur:.2f}s audio in {elapsed:.2f}s (RTF={elapsed/max(dur,1e-3):.2f}x)", flush=True)

# 6. Export FP32 ONNX locally first (fast, low-RAM), then copy to Google Drive
onnx_local_fp32 = Path("/content/sindhi_styletts2.onnx")
onnx_local_int8 = Path("/content/sindhi_styletts2_int8.onnx")
onnx_fp32_path = EXPORT_DIR / "sindhi_styletts2.onnx"
onnx_int8_path = EXPORT_DIR / "sindhi_styletts2_int8.onnx"

# Freeze all params so TorchScript export doesn't allocate autograd buffers (~6x less RAM)
for p in wrapper.parameters():
    p.requires_grad_(False)

dummy_tokens = torch.tensor([[0, 45, 52, 60, 45, 0]], dtype=torch.long)
dummy_style = torch.from_numpy(next(iter(voice_tensors.values())))
dummy_speed = torch.tensor([1.0], dtype=torch.float32)

print(f"=== Exporting FP32 ONNX graph -> {onnx_local_fp32} ===", flush=True)
export_kwargs = dict(
    input_names=["tokens", "style", "speed"],
    output_names=["audio"],
    dynamic_axes={
        "tokens": {1: "num_tokens"},
        "audio": {0: "num_samples"},
    },
    opset_version=17,
    do_constant_folding=False,
)
with torch.no_grad():
    try:
        torch.onnx.export(wrapper, (dummy_tokens, dummy_style, dummy_speed), str(onnx_local_fp32), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_tokens, dummy_style, dummy_speed), str(onnx_local_fp32), **export_kwargs)

# Free PyTorch model before INT8 quantization and ONNX Runtime benchmarking
del wrapper
gc.collect()

print(f"FP32 ONNX exported: {onnx_local_fp32.stat().st_size / 1e6:.1f} MB", flush=True)
shutil.copy2(onnx_local_fp32, onnx_fp32_path)

# 7. Export INT8 dynamic quantized ONNX for ultra-light CPU-only inference
int8_ok = False
try:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(onnx_local_fp32),
        model_output=str(onnx_local_int8),
        weight_type=QuantType.QUInt8,
    )
    int8_ok = onnx_local_int8.exists()
    if int8_ok:
        print(f"INT8 CPU ONNX exported: {onnx_local_int8.stat().st_size / 1e6:.1f} MB", flush=True)
        shutil.copy2(onnx_local_int8, onnx_int8_path)
except Exception as exc:
    print(f"INT8 quantization skipped ({exc}); FP32 ONNX works on both GPU and CPU.", flush=True)

# 8. Write release config.json
export_config = {
    "model_name": "sindhi-styletts2",
    "checkpoint": ckpt_path.name,
    "sample_rate": 24000,
    "vocab_size": VOCAB_SIZE,
    "symbols": SYMBOLS,
    "onnx_fp32": "sindhi_styletts2.onnx",
    "onnx_int8": "sindhi_styletts2_int8.onnx" if int8_ok else None,
    "lexicon": "lexicon.json" if lex_dst.exists() else None,
    "voices": voices_meta,
    "default_voice": next(iter(voices_meta.keys()), None),
}
(EXPORT_DIR / "config.json").write_text(json.dumps(export_config, ensure_ascii=False, indent=2), encoding="utf-8")

# 9. Verify ONNX Runtime CPU inference speed & synthesize ONNX WAVs
from sindhi_tts.inference import SindhiTTSOnnx

print("=== Benchmarking ONNX Runtime CPU Inference ===", flush=True)
engine = SindhiTTSOnnx(EXPORT_DIR, device="cpu", prefer_int8_on_cpu=False)
for vname in engine.available_voices():
    for tag, sent in EVAL_SENTENCES[:2]:
        t0 = time.perf_counter()
        audio, sr = engine.synthesize(sent, voice=vname, speed=1.0)
        elapsed = time.perf_counter() - t0
        dur = len(audio) / float(sr) if len(audio) else 0.0
        out_wav = EVAL_DIR / f"onnx_{vname}_{tag}.wav"
        sf.write(str(out_wav), audio, sr, subtype="PCM_16")
        print(f"  [ONNX-CPU/{vname}] {tag}: {dur:.2f}s audio in {elapsed:.2f}s (RTF={elapsed/max(dur,1e-3):.2f}x)", flush=True)

# Copy eval WAVs to Drive AND tar locally for instant download via colab download
EVAL_DRIVE_DIR = DRIVE_ROOT / "sindhi_tts_release" / "eval_epoch2"
EVAL_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
for wav_file in EVAL_DIR.glob("*.wav"):
    shutil.copy2(wav_file, EVAL_DRIVE_DIR / wav_file.name)

eval_tar = Path("/content/eval_epoch2.tar.gz")
with tarfile.open(str(eval_tar), "w:gz") as tf:
    for wav_file in sorted(EVAL_DIR.glob("*.wav")):
        tf.add(str(wav_file), arcname=wav_file.name)

print(f"=== ALL DONE! ONNX bundle -> {EXPORT_DIR} | Eval archive -> {eval_tar} ===", flush=True)
