"""Colab comparison script: synthesize the same Perso-Arabic Sindhi sentences
from every saved StyleTTS2 checkpoint (`epoch_2nd_*.pth`) on Google Drive
so the user can compare audio quality side-by-side by ear.

Outputs `/content/epoch_compare.tar.gz` containing:
  epoch_compare/ep1_male_01_greeting.wav
  epoch_compare/ep1_female_01_greeting.wav
  ...
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import yaml

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "soundfile", "librosa", "munch", "pyyaml", "einops", "einops-exts", "transformers",
])

import soundfile as sf
import torch
from munch import Munch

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
from sindhi_tts.text import SindhiG2P, TextCleaner


def _recursive_munch(d):
    if isinstance(d, dict):
        return Munch({k: _recursive_munch(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_recursive_munch(x) for x in d]
    return d


def _synth_one(model, tokens: list[int], ref_s: torch.Tensor, device: str) -> np.ndarray:
    t = torch.LongTensor(tokens).unsqueeze(0).to(device)
    input_lengths = torch.LongTensor([t.shape[-1]]).to(device)
    text_mask = torch.zeros(1, t.shape[-1], dtype=torch.bool, device=device)

    with torch.no_grad():
        t_en = model.text_encoder(t, input_lengths, text_mask)
        bert_dur = model.bert(t, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

        s = ref_s[:, 128:]
        ref = ref_s[:, :128]
        d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = model.predictor.duration_proj(x)
        duration = torch.sigmoid(duration).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1).long()

        total_dur = int(pred_dur.sum().item())
        pred_aln_trg = torch.zeros(t.shape[-1], total_dur, device=device)
        c_frame = 0
        for i, dur in enumerate(pred_dur):
            d_i = int(dur.item())
            pred_aln_trg[i, c_frame:c_frame + d_i] = 1
            c_frame += d_i

        en = d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0)
        F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
        asr = t_en @ pred_aln_trg.unsqueeze(0)
        out = model.decoder(asr, F0_pred, N_pred, ref.squeeze().unsqueeze(0))
        wav = out.squeeze().detach().cpu().numpy().astype(np.float32)
    return wav


RUN_DIR = DRIVE_ROOT / "sindhi_tts_runs" / "styletts2_v1"
VOICES_DIR = DRIVE_ROOT / "sindhi_tts_release" / "sindhi-styletts2-onnx" / "voices"
LEXICON_PATH = DRIVE_ROOT / "sindhi_tts_release" / "sindhi-styletts2-onnx" / "lexicon.json"
OUT_DIR = Path("/content/epoch_compare")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ckpts = sorted(RUN_DIR.glob("epoch_2nd_*.pth"))
target_epochs = {1, 3, 5}  # Epoch 2, Epoch 4, Epoch 6
ckpts = [c for c in ckpts if int(c.stem.split("_")[-1]) in target_epochs] or ckpts
assert ckpts, f"No epoch_2nd_*.pth checkpoints found in {RUN_DIR}"
print(f"Found {len(ckpts)} checkpoints: {[c.name for c in ckpts]}", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = yaml.safe_load((REPO_DIR / "configs" / "styletts2_sindhi.yml").read_text(encoding="utf-8"))
aux_asr = DRIVE_ROOT / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth"
cfg["ASR_path"] = str(aux_asr if aux_asr.exists() else STYLETTS2_DIR / "Utils" / "ASR" / "epoch_00080.pth")

g2p = SindhiG2P()
if LEXICON_PATH.exists():
    import json as _json
    g2p.lexicon.update(_json.loads(LEXICON_PATH.read_text(encoding="utf-8")))
cleaner = TextCleaner()
sentences = [
    (
        "01_long_story",
        "اسلام عليڪم، سنڌ ڌرتي پنهنجي قديم تهذيب، علم، ادب ۽ مهمان نوازيءَ جي ڪري سڄي دنيا ۾ مشهور آهي. "
        "هتي جا ٻار ۽ وڏا سڀ سنڌي ٻوليءَ سان ڏاڍو پيار ڪن ٿا ۽ ڳوٺن توڙي شهرن ۾ محبت ۽ امن سان گڏجي رهن ٿا.",
    ),
    (
        "02_long_news",
        "اڄ ڪراچي، حيدرآباد ۽ ڄامشورو ۾ موسم خوشگوار رهندي ۽ گرمي پد 28 ڊگري تائين رهڻ جو امڪان آهي. "
        "موسميات کاتي موجب سڀاڻي هلڪي برسات پئجي سگهي ٿي، جنهن سان هوا ۾ ٿڌاڻ ۽ تازگي وڌي ويندي.",
    ),
]
voices = {
    "female": torch.from_numpy(np.load(VOICES_DIR / "sindhi_female.npy").astype(np.float32).reshape(1, 256)).to(device),
    "male": torch.from_numpy(np.load(VOICES_DIR / "sindhi_male.npy").astype(np.float32).reshape(1, 256)).to(device),
}

text_aligner = load_ASR_models(cfg["ASR_path"], cfg["ASR_config"])
pitch_extractor = load_F0_models(cfg["F0_path"])
plbert = load_plbert(cfg["PLBERT_dir"])
model_params = _recursive_munch(cfg["model_params"])
model = build_model(model_params, text_aligner, pitch_extractor, plbert)
for k in model:
    model[k].eval().to(device)

for ckpt in ckpts:
    ep_num = int(ckpt.stem.split("_")[-1]) + 1
    print(f"=== Generating Epoch {ep_num} ({ckpt.name}) ===", flush=True)
    state = torch.load(str(ckpt), map_location="cpu")
    params = state.get("net", state)
    for key in model:
        if key in params:
            try:
                model[key].load_state_dict(params[key])
            except Exception:
                cleaned = {k.replace("module.", ""): v for k, v in params[key].items()}
                model[key].load_state_dict(cleaned, strict=False)
        model[key].eval()
    del state, params
    gc.collect()

    for vname, ref_s in voices.items():
        for tag, text in sentences:
            ipa = g2p.phonemize(text)
            tokens = [0] + cleaner(ipa) + [0]
            wav = _synth_one(model, tokens, ref_s, device)
            out_wav = OUT_DIR / f"ep{ep_num}_{vname}_{tag}.wav"
            sf.write(str(out_wav), wav, 24000)
            print(f"  Saved {out_wav.name} ({len(wav)/24000:.2f}s)", flush=True)

tar_out = Path("/content/epoch_compare.tar.gz")
with tarfile.open(tar_out, "w:gz") as tf:
    tf.add(OUT_DIR, arcname="epoch_compare")
print(f"=== DONE! Archive: {tar_out} ({tar_out.stat().st_size / 1e6:.2f} MB) ===", flush=True)
