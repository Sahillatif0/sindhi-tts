"""Generate reference Perso-Arabic Sindhi WAV samples from an exported ONNX bundle.

Tests all 4 Sindhi implosives (ٻ ڄ ڏ ڳ), retroflexes, aspirates, numbers,
and both Male & Female studio voices on CPU and/or GPU.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_DIR = Path("/content/sindhi-tts")
if REPO_DIR.exists() and str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from sindhi_tts.inference import SindhiTTSOnnx

EVAL_SENTENCES = [
    ("01_greeting", "سلام، توهان ڪيئن آهيو؟"),
    ("02_implosives", "ٻار ڄامشورو کان ڏوڪري ۽ ڳوٺ ويا."),
    ("03_numbers", "سنڌي ٻولي 2026 ۾ 100% مقامي آواز سان ڳالهائي سگهي ٿي."),
    ("04_aspirates", "گهر ۾ پاڻي، کير، ۽ ڦل موجود آهن."),
    ("05_news", "تعليم ۽ صحت هر انسان جو بنيادي حق آهي."),
]


def run_eval(model_dir: str | Path, out_dir: str | Path, device: str = "cpu") -> None:
    engine = SindhiTTSOnnx(model_dir, device=device)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    voices = engine.available_voices() or [None]
    print(f"Loaded ONNX bundle ({engine.onnx_path.name}) | providers={engine.providers} | voices={voices}")

    for voice in voices:
        vlabel = voice or "default"
        for tag, text in EVAL_SENTENCES:
            t0 = time.perf_counter()
            audio, sr = engine.synthesize(text, voice=voice, speed=1.0)
            elapsed = time.perf_counter() - t0
            dur = len(audio) / float(sr) if len(audio) else 0.0
            rtf = elapsed / dur if dur > 0 else 0.0
            out_wav = out_root / f"{vlabel}_{tag}.wav"
            engine.synthesize_to_file(text, out_wav, voice=voice, speed=1.0)
            print(f"  [{vlabel}] {tag}: {dur:.2f}s audio in {elapsed:.2f}s (RTF={rtf:.2f}x) -> {out_wav.name}")


if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/sindhi_tts_release/sindhi-styletts2-onnx"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "/content/drive/MyDrive/sindhi_tts_release/eval_samples"
    dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    run_eval(model_path, out_path, device=dev)
