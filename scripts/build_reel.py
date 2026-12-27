"""Build a clean, 100% watermark-free 1080x1920 (9:16) 30fps MP4 launch reel
for Sindhi Voice AI (sindhi-asr + sindhi-tts) using the generated 9:16 assets
and real Epoch 2 sindhi-tts voiceover WAVs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "outputs" / "reel_assets"
VO_DIR = ROOT / "outputs" / "reel_voiceover"
OUT_MP4 = ROOT / "outputs" / "sindhi_voice_ai_reel_v2.mp4"
OUT_WAV = ROOT / "outputs" / "reel_assets" / "full_audio.wav"

W, H, FPS = 1080, 1920, 30


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_H1 = _font(64, bold=True)
FONT_H2 = _font(44, bold=True)
FONT_BODY = _font(36, bold=False)
FONT_SMALL = _font(30, bold=False)
FONT_TAG = _font(28, bold=True)


def _load_cover(path: Path) -> Image.Image:
    img = Image.open(path).convert("RGB")
    iw, ih = img.size
    scale = max(W / iw, H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - W) // 2
    y0 = (nh - H) // 2
    return img.crop((x0, y0, x0 + W, y0 + H))


def _ken_burns(img: Image.Image, t: float, zoom_end: float = 1.08) -> Image.Image:
    z = 1.0 + (zoom_end - 1.0) * t
    cw, ch = int(W / z), int(H / z)
    x0 = (W - cw) // 2
    y0 = (H - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.BILINEAR)


def _draw_gradient_bottom(frame: Image.Image, height: int = 700, alpha_max: int = 210) -> Image.Image:
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for y in range(H - height, H):
        a = int(alpha_max * ((y - (H - height)) / height) ** 1.4)
        d.line([(0, y), (W, y)], fill=(8, 12, 20, a))
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def _draw_centered_text(draw: ImageDraw.ImageDraw, lines: list[str], y_start: int, font, fill, line_gap: int = 16):
    y = y_start
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((W - tw) // 2, y), line, font=font, fill=fill)
        y += th + line_gap


def _draw_waveform(draw: ImageDraw.ImageDraw, y_center: int, amp: float, phase: float, color=(56, 189, 248)):
    bars = 36
    bar_w = 12
    gap = 10
    total_w = bars * bar_w + (bars - 1) * gap
    x0 = (W - total_w) // 2
    for i in range(bars):
        env = np.sin(np.pi * i / (bars - 1))
        wave = 0.25 + 0.75 * abs(np.sin(phase * 2.2 + i * 0.45))
        h = int(max(14, 150 * env * wave * (0.35 + 0.65 * amp)))
        x = x0 + i * (bar_w + gap)
        draw.rounded_rectangle([x, y_center - h // 2, x + bar_w, y_center + h // 2], radius=6, fill=color)


def _envelope_at(wav: np.ndarray, sr: int, t_sec: float) -> float:
    idx = int(t_sec * sr)
    win = int(0.05 * sr)
    chunk = wav[max(0, idx - win):min(len(wav), idx + win)]
    if len(chunk) == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    return float(min(1.0, rms / 0.16))


def main() -> None:
    sr = 24000
    w1, sr1 = sf.read(str(VO_DIR / "01_avatar_intro_female.wav"), dtype="float32")
    w2, sr2 = sf.read(str(VO_DIR / "02_demo_male.wav"), dtype="float32")
    w3, sr3 = sf.read(str(VO_DIR / "03_outro_female.wav"), dtype="float32")
    assert sr1 == sr and sr2 == sr and sr3 == sr

    s1_dur = 4.5
    s2_dur = len(w1) / sr + 0.4
    s3_dur = len(w2) / sr + 0.5
    s4_dur = len(w3) / sr + 1.0
    total_dur = s1_dur + s2_dur + s3_dur + s4_dur

    full_audio = np.zeros(int(total_dur * sr) + sr, dtype=np.float32)
    def place(wav: np.ndarray, start_s: float):
        i = int(start_s * sr)
        full_audio[i:i + len(wav)] += wav

    t_s2 = s1_dur
    t_s3 = t_s2 + s2_dur
    t_s4 = t_s3 + s3_dur
    place(w1, t_s2 + 0.15)
    place(w2, t_s3 + 0.2)
    place(w3, t_s4 + 0.2)
    full_audio = full_audio[:int(total_dur * sr)]
    sf.write(str(OUT_WAV), full_audio, sr)

    img1 = _load_cover(ASSETS / "scene1_student_real.png")
    img2 = _load_cover(ASSETS / "scene2_avatar_real.png")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(OUT_WAV),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    n_frames = int(total_dur * FPS)
    for fi in range(n_frames):
        t = fi / FPS
        if t < t_s2:
            # Scene 1: Late-night student hook
            p = t / s1_dur
            frame = _draw_gradient_bottom(_ken_burns(img1, p, 1.09), height=760, alpha_max=225)
            d = ImageDraw.Draw(frame)
            d.rounded_rectangle([320, 1280, 760, 1345], radius=32, fill=(56, 189, 248))
            _draw_centered_text(d, ["SINDHI VOICE AI"], 1294, FONT_TAG, (8, 12, 20), 0)
            _draw_centered_text(d, ["Why couldn't AI speak", "real Sindhi offline?", "So I built it."], 1400, FONT_H1, (255, 255, 255), 18)
        elif t < t_s3:
            # Scene 2: Sindhi TTS Avatar Demo
            p = (t - t_s2) / s2_dur
            frame = _draw_gradient_bottom(_ken_burns(img2, p, 1.05), height=640, alpha_max=220)
            d = ImageDraw.Draw(frame)
            amp = _envelope_at(full_audio, sr, t)
            d.rounded_rectangle([245, 1360, 835, 1425], radius=32, fill=(16, 185, 129))
            _draw_centered_text(d, ["LIVE VOICE • SINDHI-TTS (FEMALE)"], 1375, FONT_TAG, (8, 12, 20), 0)
            _draw_waveform(d, 1540, amp, t * 4.0, color=(56, 189, 248))
            _draw_centered_text(d, ["100% Local • 144 MB CPU ONNX", "Zero PyTorch Required"], 1665, FONT_BODY, (226, 232, 240), 12)
        elif t < t_s4:
            # Scene 3: STT -> TTS Pipeline Card
            frame = Image.new("RGB", (W, H), (10, 15, 28))
            d = ImageDraw.Draw(frame)
            amp = _envelope_at(full_audio, sr, t)
            _draw_centered_text(d, ["OPEN-SOURCE VOICE STACK"], 260, FONT_TAG, (56, 189, 248), 0)
            _draw_centered_text(d, ["STT  ->  TTS  Locally"], 330, FONT_H1, (255, 255, 255), 12)

            d.rounded_rectangle([90, 520, 990, 820], radius=32, fill=(20, 29, 48), outline=(56, 189, 248), width=3)
            _draw_centered_text(d, ["1. SINDHI-ASR (Whisper-Medium)"], 575, FONT_H2, (56, 189, 248), 10)
            _draw_centered_text(d, ["Speech  ->  Perso-Arabic Text", "Trained on FLEURS + Rasa Sindhi"], 665, FONT_BODY, (226, 232, 240), 14)

            d.rounded_rectangle([90, 880, 990, 1180], radius=32, fill=(20, 29, 48), outline=(16, 185, 129), width=3)
            _draw_centered_text(d, ["2. SINDHI-TTS (StyleTTS2 ONNX)"], 935, FONT_H2, (16, 185, 129), 10)
            _draw_centered_text(d, ["Male + Female 24 kHz Voices", "GPU (FP32)  &  CPU (INT8 144 MB)"], 1025, FONT_BODY, (226, 232, 240), 14)

            d.rounded_rectangle([245, 1300, 835, 1365], radius=32, fill=(245, 158, 11))
            _draw_centered_text(d, ["NOW PLAYING • MALE VOICE DEMO"], 1315, FONT_TAG, (8, 12, 20), 0)
            _draw_waveform(d, 1510, amp, t * 4.2, color=(16, 185, 129))
        else:
            # Scene 4: End-Card CTA
            frame = Image.new("RGB", (W, H), (8, 12, 22))
            d = ImageDraw.Draw(frame)
            amp = _envelope_at(full_audio, sr, t)
            _draw_centered_text(d, ["100% OPEN SOURCE"], 520, FONT_TAG, (16, 185, 129), 0)
            _draw_centered_text(d, ["Sindhi Voice AI"], 600, FONT_H1, (255, 255, 255), 14)
            _draw_centered_text(d, ["Perso-Arabic STT + TTS"], 700, FONT_H2, (148, 163, 184), 0)

            d.rounded_rectangle([100, 880, 980, 1020], radius=28, fill=(20, 29, 48), outline=(56, 189, 248), width=3)
            _draw_centered_text(d, ["huggingface.co/sahillatif0/sindhi-tts"], 925, FONT_BODY, (255, 255, 255), 0)

            d.rounded_rectangle([100, 1070, 980, 1210], radius=28, fill=(20, 29, 48), outline=(16, 185, 129), width=3)
            _draw_centered_text(d, ["github.com/Sahillatif0/sindhi-asr"], 1115, FONT_BODY, (255, 255, 255), 0)

            _draw_waveform(d, 1400, amp, t * 3.8, color=(56, 189, 248))
            _draw_centered_text(d, ["Download Free • Run Offline"], 1580, FONT_H2, (226, 232, 240), 0)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode(errors="ignore")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}):\n{err[-1000:]}")
    print(f"BUILT REEL: {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB, {total_dur:.2f}s)")


if __name__ == "__main__":
    main()
