"""Gradio web UI for local & Hugging Face Space Perso-Arabic Sindhi TTS.

Works on GPU (CUDA / DirectML / CoreML) and CPU-only machines via ONNX Runtime.

Run locally:
    SINDHI_TTS_MODEL_DIR=./models/sindhi-styletts2-onnx python app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import gradio as gr
import numpy as np

from sindhi_tts.inference import SindhiTTSOnnx
from sindhi_tts.text import normalize_sindhi_text

MODEL_DIR = os.environ.get("SINDHI_TTS_MODEL_DIR", "./models/sindhi-styletts2-onnx")
DEVICE = os.environ.get("SINDHI_TTS_DEVICE", "auto")

_ENGINE: SindhiTTSOnnx | None = None


def _get_engine() -> SindhiTTSOnnx:
    global _ENGINE
    if _ENGINE is None:
        if not Path(MODEL_DIR).exists():
            raise gr.Error(
                f"Model directory not found: {MODEL_DIR}. "
                "Download the exported ONNX bundle or set SINDHI_TTS_MODEL_DIR."
            )
        _ENGINE = SindhiTTSOnnx(MODEL_DIR, device=DEVICE)
    return _ENGINE


EXAMPLES = [
    ["سلام، توهان ڪيئن آهيو؟", "sindhi_female", 1.0],
    ["ٻار ڄامشورو کان ڏوڪري ۽ ڳوٺ ويا.", "sindhi_female", 1.0],
    ["سنڌي ٻولي 2026 ۾ 100% مقامي آواز سان ڳالهائي سگهي ٿي.", "sindhi_male", 1.0],
    ["گهر ۾ پاڻي، کير، ۽ ڦل موجود آهن.", "sindhi_male", 1.0],
    ["تعليم ۽ صحت هر انسان جو بنيادي حق آهي.", "sindhi_female", 1.0],
]

CUSTOM_CSS = """
.rtl-sindhi textarea {
    direction: rtl;
    text-align: right;
    font-size: 1.25rem !important;
    line-height: 2.0 !important;
    font-family: "Noto Naskh Arabic", "MB Latifi", "Segoe UI", Tahoma, sans-serif;
}
"""


def synthesize_ui(text: str, voice: str, speed: float):
    if not text or not text.strip():
        raise gr.Error("مهرباني ڪري سنڌي متن لکو (Please enter Perso-Arabic Sindhi text).")

    eng = _get_engine()
    norm = normalize_sindhi_text(text)
    ipa = eng.g2p.phonemize(norm, normalize=False)

    t0 = time.perf_counter()
    audio, sr = eng.synthesize(text, voice=voice, speed=float(speed))
    elapsed = time.perf_counter() - t0
    dur = len(audio) / float(sr) if len(audio) else 0.0
    rtf = elapsed / dur if dur > 0 else 0.0

    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    status = (
        f"Duration: **{dur:.2f}s** | Latency: **{elapsed:.2f}s** | "
        f"RTF: **{rtf:.2f}x** | Providers: `{', '.join(eng.providers)}` | Model: `{eng.onnx_path.name}`"
    )
    return (sr, pcm16), norm, ipa, status


def build_demo() -> gr.Blocks:
    default_voices = ["sindhi_female", "sindhi_male"]
    if Path(MODEL_DIR).exists():
        try:
            default_voices = _get_engine().available_voices() or default_voices
        except Exception:
            pass

    with gr.Blocks(title="سنڌي آواز — Perso-Arabic Sindhi TTS", css=CUSTOM_CSS) as demo:
        gr.Markdown(
            "# سنڌي آواز — Perso-Arabic Sindhi TTS\n"
            "Local open-source **StyleTTS2 (24 kHz HiFi-GAN ONNX)** supporting both **GPU** and **CPU-only** inference, "
            "with native Perso-Arabic normalization, number expansion, and 52-letter Sindhi phonology "
            "(implosives `ٻ ڄ ڏ ڳ`, retroflexes, and aspirates)."
        )

        with gr.Row():
            with gr.Column(scale=3):
                text_in = gr.Textbox(
                    label="سنڌي متن (Perso-Arabic Sindhi Text)",
                    placeholder="هتي سنڌي متن لکو... مثلاً: سلام، توهان ڪيئن آهيو؟",
                    lines=4,
                    elem_classes=["rtl-sindhi"],
                )
                with gr.Row():
                    voice_in = gr.Radio(
                        choices=default_voices,
                        value=default_voices[0],
                        label="آواز (Voice)",
                    )
                    speed_in = gr.Slider(
                        minimum=0.7,
                        maximum=1.4,
                        value=1.0,
                        step=0.05,
                        label="رفتار (Speed)",
                    )
                btn = gr.Button("آواز ٺاهيو / Generate Speech", variant="primary")

            with gr.Column(scale=2):
                audio_out = gr.Audio(label="تيار ڪيل آواز (24 kHz WAV)", type="numpy")
                status_out = gr.Markdown()
                with gr.Accordion("Frontend Debug (Normalized Text & IPA)", open=False):
                    norm_out = gr.Textbox(label="Normalized Sindhi", elem_classes=["rtl-sindhi"])
                    ipa_out = gr.Textbox(label="StyleTTS2 IPA Phonemes")

        gr.Examples(
            examples=EXAMPLES,
            inputs=[text_in, voice_in, speed_in],
            label="مثال (Sample Perso-Arabic Sindhi Sentences)",
        )

        btn.click(
            fn=synthesize_ui,
            inputs=[text_in, voice_in, speed_in],
            outputs=[audio_out, norm_out, ipa_out, status_out],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
