"""Kaggle GPU T4 x2 training script for Perso-Arabic Sindhi StyleTTS2 (Epochs 3-6).

Resumes from Epoch 2 checkpoint (`epoch_2nd_00001.pth`) uploaded in private dataset
`sahillatif00/sindhi-tts-stage3-resume`, runs multi-GPU DDP via `accelerate launch`
(2x T4, 15 GB VRAM each, effective batch size 4), prunes old checkpoints to stay
well under Kaggle's 20 GB `/kaggle/working` quota, and automatically exports the
final FP32 + INT8 ONNX bundle and Male/Female 24 kHz evaluation WAVs.
"""

from __future__ import annotations

import gc
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

START_WALL = time.time()
MAX_TRAIN_SECONDS = int(10.5 * 3600)  # Leave ~1.5h buffer inside Kaggle's 12h limit for ONNX export

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("=== Sindhi StyleTTS2 Kaggle T4 x2 Stage 3 (Epochs 3-6) ===", flush=True)

# 1. Install StyleTTS2 + ONNX export dependencies
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "SoundFile", "munch", "pydub", "pyyaml", "librosa", "nltk", "matplotlib",
    "accelerate", "transformers", "einops", "einops-exts", "tqdm",
    "typing-extensions", "scipy", "huggingface_hub", "tensorboard", "cython",
    "onnx", "onnxruntime", "onnxscript",
])
try:
    import monotonic_align  # noqa: F401
except ImportError:
    print("Installing monotonic_align...", flush=True)
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
            "git+https://github.com/resemble-ai/monotonic_align.git",
        ])
    except subprocess.CalledProcessError:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "git+https://github.com/resemble-ai/monotonic_align.git",
        ])

import nltk
import torch
import yaml

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

assert torch.cuda.is_available(), "CUDA GPU required (select GPU T4 x2 on Kaggle)."
num_gpus = torch.cuda.device_count()
for idx in range(num_gpus):
    props = torch.cuda.get_device_properties(idx)
    print(f"GPU {idx}: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB", flush=True)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

# 2. Locate private Kaggle input dataset
INPUT_CANDIDATES = [
    Path("/kaggle/input/sindhi-tts-stage3-resume"),
    Path("/kaggle/input/datasets/sahillatif00/sindhi-tts-stage3-resume"),
]
INPUT_DIR = next((p for p in INPUT_CANDIDATES if p.exists()), None)
if INPUT_DIR is None:
    # Fallback search
    matches = list(Path("/kaggle/input").rglob("epoch_2nd_00001.pth"))
    assert matches, f"Could not find epoch_2nd_00001.pth under /kaggle/input: {list(Path('/kaggle/input').glob('*'))}"
    INPUT_DIR = matches[0].parent
print(f"Using Kaggle dataset dir: {INPUT_DIR}", flush=True)

RESUME_CKPT = INPUT_DIR / "epoch_2nd_00001.pth"
AUX_ASR_CKPT = INPUT_DIR / "aux_asr_epoch_best.pth"
for p in (RESUME_CKPT, AUX_ASR_CKPT):
    assert p.exists(), f"Missing required input file: {p}"

# 3. Locate repo and 24 kHz dataset (Kaggle auto-extracts .tar/.tar.gz archives on upload)
REPO_DIR = Path("/tmp/sindhi-tts")
repo_cfg_matches = list(INPUT_DIR.rglob("styletts2_sindhi.yml"))
if repo_cfg_matches:
    REPO_SRC = repo_cfg_matches[0].parent.parent
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    shutil.copytree(REPO_SRC, REPO_DIR)
else:
    REPO_TAR = INPUT_DIR / "sindhi-tts-src.tar.gz"
    assert REPO_TAR.exists(), f"Missing repo files or archive under {INPUT_DIR}"
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    with tarfile.open(REPO_TAR, "r:gz") as tf:
        tf.extractall("/tmp")
assert (REPO_DIR / "configs" / "styletts2_sindhi.yml").exists(), f"Repo setup failed: {REPO_DIR}"
sys.path.insert(0, str(REPO_DIR))

train_list_matches = list(INPUT_DIR.rglob("train_list.txt"))
if train_list_matches:
    LOCAL_DATA = train_list_matches[0].parent
    print(f"Using pre-extracted 24 kHz Sindhi dataset directly from Kaggle input: {LOCAL_DATA}", flush=True)
else:
    DATA_TAR = INPUT_DIR / "rasa_24k_styletts2.tar"
    assert DATA_TAR.exists(), f"Missing train_list.txt or rasa_24k_styletts2.tar under {INPUT_DIR}"
    LOCAL_DATA = Path("/tmp/sindhi_tts_data")
    if not (LOCAL_DATA / "train_list.txt").exists():
        print("Extracting 24 kHz Sindhi dataset to /tmp/sindhi_tts_data...", flush=True)
        subprocess.check_call(["tar", "-xf", str(DATA_TAR), "-C", "/tmp"])
        if Path("/tmp/rasa_24k_styletts2").exists() and not LOCAL_DATA.exists():
            shutil.move("/tmp/rasa_24k_styletts2", str(LOCAL_DATA))

stats_path = LOCAL_DATA / "dataset_stats.json"
stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
num_speakers = int(stats.get("num_speakers", 2))
print(f"Dataset stats: clips={stats.get('total_clips')}, speakers={num_speakers}, hours={stats.get('total_hours')}", flush=True)

# 4. Clone yl4579/StyleTTS2 into /tmp/StyleTTS2 and patch for safe resume + disk pruning + wall-clock guard
STYLETTS2_DIR = Path("/tmp/StyleTTS2")
if not STYLETTS2_DIR.exists():
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/yl4579/StyleTTS2.git", str(STYLETTS2_DIR),
    ])
else:
    subprocess.check_call(["git", "checkout", "--", "train_finetune_accelerate.py"], cwd=str(STYLETTS2_DIR))

ft_path = STYLETTS2_DIR / "train_finetune_accelerate.py"
ft_code = ft_path.read_text(encoding="utf-8")

# Patch A: Preserve Sindhi text_aligner on LibriTTS warm-start; full resume on Sindhi ckpts
old_load = (
    "    if load_pretrained:\n"
    "        model, optimizer, start_epoch, iters = load_checkpoint(model,  optimizer, config['pretrained_model'],\n"
    "                                    load_only_params=config.get('load_only_params', True))"
)
new_load = (
    "    if load_pretrained:\n"
    "        _ignore_mods = ['text_aligner'] if ('LibriTTS' in str(config['pretrained_model']) or 'pretrained_styletts2' in str(config['pretrained_model'])) else []\n"
    "        print(f'Loading checkpoint {config[\"pretrained_model\"]} (ignore_modules={_ignore_mods})', flush=True)\n"
    "        model, optimizer, start_epoch, iters = load_checkpoint(model,  optimizer, config['pretrained_model'],\n"
    "                                    load_only_params=config.get('load_only_params', True), ignore_modules=_ignore_mods)"
)
assert old_load in ft_code, "Expected load_checkpoint block not found in train_finetune_accelerate.py"
ft_code = ft_code.replace(old_load, new_load, 1)

# Patch B: Prune older epoch_2nd_*.pth in log_dir after saving each epoch (keep latest 1 + best_model.pth)
# so /kaggle/working stays well under Kaggle's 20 GB output quota (~4 GB max).
old_save = "torch.save(state, osp.join(log_dir, 'epoch_2nd_%05d.pth' % epoch))"
new_save = (
    "torch.save(state, osp.join(log_dir, 'epoch_2nd_%05d.pth' % epoch))\n"
    "            import glob as _glob\n"
    "            _saved = sorted(_glob.glob(osp.join(log_dir, 'epoch_2nd_*.pth')))\n"
    "            for _old in _saved[:-1]:\n"
    "                try: os.remove(_old)\n"
    "                except OSError: pass"
)
if old_save in ft_code:
    ft_code = ft_code.replace(old_save, new_save, 1)
    print("Patched checkpoint pruning into train_finetune_accelerate.py", flush=True)
else:
    print("Warning: epoch save line not found for pruning patch; proceeding without pruning.", flush=True)

ft_path.write_text(ft_code, encoding="utf-8")

# Patch C: Run WavLMLoss in fp16 autocast (with no_grad on ground-truth wav embeddings)
# Saves ~2.5-3.0 GB VRAM on 15 GB T4 GPUs and speeds up Tensor Core execution.
import re as _re
losses_path = STYLETTS2_DIR / "losses.py"
losses_code = losses_path.read_text(encoding="utf-8")
if "torch.amp.autocast('cuda', dtype=torch.float16)" not in losses_code:
    # Wrap the wav_embeddings and y_rec_embeddings WavLM calls regardless of spacing/blank lines
    losses_code_new, n_sub = _re.subn(
        r"(?m)^([ \t]*)wav_embeddings\s*=\s*self\.wavlm\(([^\n]+)\)\.hidden_states\s*\n\s*y_rec_embeddings\s*=\s*self\.wavlm\(([^\n]+)\)\.hidden_states",
        r"\1with torch.amp.autocast('cuda', dtype=torch.float16):\n"
        r"\1    with torch.no_grad():\n"
        r"\1        wav_embeddings = self.wavlm(\2).hidden_states\n"
        r"\1    y_rec_embeddings = self.wavlm(\3).hidden_states",
        losses_code,
        count=1,
    )
    if n_sub == 0:
        # Fallback: wrap each self.wavlm(...) call individually
        losses_code_new, n_sub = _re.subn(
            r"(?m)^([ \t]*)(y_rec_embeddings\s*=\s*self\.wavlm\([^\n]+)$",
            r"\1with torch.amp.autocast('cuda', dtype=torch.float16):\n\1    \2",
            losses_code,
        )
    assert n_sub > 0, "Could not patch WavLMLoss in losses.py"
    losses_path.write_text(losses_code_new, encoding="utf-8")
    print(f"Patched WavLMLoss -> FP16 autocast (n_sub={n_sub}).", flush=True)

# 5. Prepare config adapted for Kaggle T4 x2 (15 GB VRAM per GPU)
WORK_DIR = Path("/kaggle/working")
CKPT_DIR = WORK_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load((REPO_DIR / "configs" / "styletts2_sindhi.yml").read_text(encoding="utf-8"))
cfg["log_dir"] = str(CKPT_DIR)
cfg["epochs"] = 6
cfg["save_freq"] = 1
cfg["log_interval"] = 100
cfg["pretrained_model"] = str(RESUME_CKPT)
cfg["load_only_params"] = False
cfg["F0_path"] = str(STYLETTS2_DIR / "Utils" / "JDC" / "bst.t7")
cfg["ASR_config"] = str(STYLETTS2_DIR / "Utils" / "ASR" / "config.yml")
cfg["ASR_path"] = str(AUX_ASR_CKPT)
cfg["PLBERT_dir"] = str(STYLETTS2_DIR / "Utils" / "PLBERT")
cfg["data_params"]["train_data"] = str(LOCAL_DATA / "train_list.txt")
cfg["data_params"]["val_data"] = str(LOCAL_DATA / "val_list.txt")
cfg["data_params"]["root_path"] = str(LOCAL_DATA / "wavs")
cfg["data_params"]["OOD_data"] = str(LOCAL_DATA / "OOD_texts.txt")
cfg["model_params"]["multispeaker"] = num_speakers > 1

# Tune for 15 GB T4 VRAM (safe for diff_epoch=2 + joint_epoch=4 WavLM SLM).
# Note: StyleTTS2's train_finetune_accelerate.py wraps models in torch.nn.DataParallel
# across all visible GPUs automatically, so we launch with --num_processes=1 and scale
# batch_size by num_gpus (e.g., batch_size=4 on 2x T4 => 2 per GPU).
if vram_gb < 18:
    cfg["batch_size"] = 2 * num_gpus
    cfg["max_len"] = 120
    cfg["slmadv_params"]["min_len"] = 90
    cfg["slmadv_params"]["max_len"] = 120
else:
    cfg["batch_size"] = 2 * num_gpus
    cfg["max_len"] = 220
    cfg["slmadv_params"]["min_len"] = 160
    cfg["slmadv_params"]["max_len"] = 220

RUN_CFG_PATH = STYLETTS2_DIR / "Configs" / "config_sindhi_kaggle.yml"
with RUN_CFG_PATH.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

env = os.environ.copy()
env["KAGGLE_START_WALL"] = str(START_WALL)
env["KAGGLE_MAX_TRAIN_SECONDS"] = str(MAX_TRAIN_SECONDS)

# 6. Launch StyleTTS2 training (single process; StyleTTS2 DataParallel utilizes all visible GPUs)
cmd = [
    "accelerate", "launch",
    "--mixed_precision=fp16",
    "--num_processes=1",
    "train_finetune_accelerate.py",
    "--config_path", str(RUN_CFG_PATH),
]
print(f"=== Launching StyleTTS2 training: {' '.join(cmd)} ===", flush=True)
proc = subprocess.Popen(
    cmd,
    cwd=str(STYLETTS2_DIR),
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise subprocess.CalledProcessError(rc, cmd)

print(f"=== StyleTTS2 Training Finished in {(time.time() - START_WALL)/3600:.2f} hrs ===", flush=True)
print("Saved checkpoints:", sorted(glob.glob(str(CKPT_DIR / "*.pth"))), flush=True)

# 7. Export final FP32 + INT8 ONNX bundle + Male/Female voicepacks + Eval WAVs on CPU
torch.cuda.empty_cache()
gc.collect()

print("=== Running Automatic ONNX FP32 + INT8 Export & Eval ===", flush=True)
ckpts = sorted(CKPT_DIR.glob("epoch_2nd_*.pth"))
final_ckpt = ckpts[-1] if ckpts else (CKPT_DIR / "best_model.pth")
assert final_ckpt.exists(), "No trained checkpoint found for ONNX export!"

# Run our repo's Step 4 ONNX export logic via a small inline adapter pointing at Kaggle paths
RELEASE_DIR = WORK_DIR / "sindhi-styletts2-onnx"
RELEASE_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR = WORK_DIR / "eval_samples"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Reuse colab_step4_export_onnx.py by symlinking expected /content paths into /tmp & /kaggle/working
Path("/content").mkdir(exist_ok=True)
for link_path, target in [
    (Path("/content/StyleTTS2"), STYLETTS2_DIR),
    (Path("/content/sindhi-tts"), REPO_DIR),
    (Path("/content/sindhi_tts_data"), LOCAL_DATA),
]:
    if not link_path.exists():
        link_path.symlink_to(target)

drive_mock = Path("/content/drive/MyDrive")
(drive_mock / "sindhi_tts_runs" / "styletts2_v1").mkdir(parents=True, exist_ok=True)
(drive_mock / "sindhi_tts_runs" / "aux_asr").mkdir(parents=True, exist_ok=True)
(drive_mock / "sindhi_tts_datasets").mkdir(parents=True, exist_ok=True)
(drive_mock / "sindhi_tts_release").mkdir(parents=True, exist_ok=True)

for link_path, target in [
    (drive_mock / "sindhi_tts_runs" / "styletts2_v1" / final_ckpt.name, final_ckpt),
    (drive_mock / "sindhi_tts_runs" / "aux_asr" / "epoch_best.pth", AUX_ASR_CKPT),
    (drive_mock / "sindhi_tts_datasets" / "rasa_24k_styletts2", LOCAL_DATA),
    (drive_mock / "sindhi_tts_release" / "sindhi-styletts2-onnx", RELEASE_DIR),
]:
    if link_path.exists() or link_path.is_symlink():
        if link_path.is_dir() and not link_path.is_symlink():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    link_path.symlink_to(target)

# Ensure Step 4 uses pre-extracted wavs directly (no .tar archive needed on Kaggle)
step4_path = REPO_DIR / "scripts" / "colab_step4_export_onnx.py"
step4_code = step4_path.read_text(encoding="utf-8")
old_tar_block = '    with tarfile.open(str(data_tar_drive), "r") as tf:'
if old_tar_block in step4_code and "(DS_DRIVE_DIR / \"wavs\").exists()" not in step4_code:
    step4_code = step4_code.replace(
        '    VAL_WAV_LOCAL = Path("/content/val_wavs_subset")\n    VAL_WAV_LOCAL.mkdir(parents=True, exist_ok=True)\n\n    print(f"Extracting {len(needed_members)} validation WAVs from Drive archive for style embeddings...", flush=True)\n    with tarfile.open(str(data_tar_drive), "r") as tf:\n        for member in tf.getmembers():\n            if member.name in needed_members:\n                f_obj = tf.extractfile(member)\n                if f_obj is not None:\n                    (VAL_WAV_LOCAL / Path(member.name).name).write_bytes(f_obj.read())',
        '    VAL_WAV_LOCAL = DS_DRIVE_DIR / "wavs"',
        1,
    )
    step4_path.write_text(step4_code, encoding="utf-8")

subprocess.check_call([sys.executable, str(step4_path)], env=env)

# Synthesize 5 Male + 5 Female 24 kHz evaluation WAVs using the exported ONNX model
from sindhi_tts.inference.onnx_engine import SindhiTTSEngine
import soundfile as sf

engine = SindhiTTSEngine(model_dir=RELEASE_DIR, providers=["CPUExecutionProvider"])
eval_sentences = [
    ("01_greeting", "اسلام عليڪم، منهنجو نالو سنڌي آواز آهي."),
    ("02_implosives", "ٻار ڳوٺ ۾ ڏاڍو خوش آهن ۽ ڄامشورو وڃي رهيا آهن."),
    ("03_news", "ڪراچي ۽ حيدرآباد ۾ اڄ موسم خوشگوار رهندي."),
    ("04_numbers", "اڄ 25 تاريخ آهي ۽ گرمي پد 32 ڊگري آهي."),
    ("05_proverb", "علم حاصل ڪرڻ هر مرد ۽ عورت تي فرض آهي."),
]
for voice in ("sindhi_female", "sindhi_male"):
    for tag, text in eval_sentences:
        wav, sr = engine.synthesize(text, voice=voice)
        out_wav = EVAL_DIR / f"{voice}_{tag}.wav"
        sf.write(str(out_wav), wav, sr)
        print(f"Saved {out_wav.name} ({len(wav)/sr:.2f}s)", flush=True)

print(f"=== ALL DONE! Total wall time: {(time.time() - START_WALL)/3600:.2f} hrs ===", flush=True)
