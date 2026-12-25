"""Command-line interface for Perso-Arabic Sindhi TTS."""

from __future__ import annotations

import argparse
import sys

from sindhi_tts.text import (
    VOCAB_SIZE,
    SindhiG2P,
    find_oov_symbols,
    normalize_sindhi_text,
    verify_sindhi_symbol_coverage,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sindhi-tts",
        description="Local Perso-Arabic Sindhi Text-to-Speech (StyleTTS2 + ONNX GPU/CPU)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_norm = sub.add_parser("normalize", help="Normalize Perso-Arabic Sindhi text")
    p_norm.add_argument("text", help="Input Perso-Arabic Sindhi text")

    p_g2p = sub.add_parser("phonemize", help="Convert Perso-Arabic Sindhi text to StyleTTS2 IPA")
    p_g2p.add_argument("text", help="Input Perso-Arabic Sindhi text")
    p_g2p.add_argument("--lexicon", default=None, help="Optional custom JSON/TSV lexicon")

    sub.add_parser("verify-vocab", help="Verify locked 178-token StyleTTS2 Sindhi IPA table")

    p_speak = sub.add_parser("speak", help="Synthesize speech to a 24 kHz WAV file via ONNX")
    p_speak.add_argument("text", help="Input Perso-Arabic Sindhi text")
    p_speak.add_argument("--model-dir", required=True, help="Path to exported ONNX bundle dir")
    p_speak.add_argument("--out", default="output.wav", help="Output WAV path")
    p_speak.add_argument("--voice", default=None, help="Voice name (e.g., speaker_0)")
    p_speak.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier")
    p_speak.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "dml", "coreml", "cpu"],
        help="Execution device (auto selects GPU if present, else CPU)",
    )

    args = parser.parse_args(argv)

    if args.command == "normalize":
        print(normalize_sindhi_text(args.text))
        return 0

    if args.command == "phonemize":
        g2p = SindhiG2P(custom_lexicon=args.lexicon)
        ipa = g2p.phonemize(args.text)
        oov = find_oov_symbols(ipa)
        print(ipa)
        if oov:
            print(f"WARNING: OOV symbols detected: {oov}", file=sys.stderr)
            return 2
        return 0

    if args.command == "verify-vocab":
        verify_sindhi_symbol_coverage()
        print(f"OK: Locked StyleTTS2 IPA table verified ({VOCAB_SIZE} tokens).")
        return 0

    if args.command == "speak":
        from sindhi_tts.inference import SindhiTTSOnnx

        engine = SindhiTTSOnnx(args.model_dir, device=args.device)
        out = engine.synthesize_to_file(args.text, args.out, voice=args.voice, speed=args.speed)
        print(f"Synthesized -> {out} (providers={engine.providers})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
