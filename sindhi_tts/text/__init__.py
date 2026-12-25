"""Perso-Arabic Sindhi text processing frontend for StyleTTS2."""

from sindhi_tts.text.g2p import SindhiG2P
from sindhi_tts.text.normalizer import canonicalize_unicode, normalize_sindhi_text
from sindhi_tts.text.numbers import expand_numbers, int_to_sindhi
from sindhi_tts.text.symbols import (
    NASAL_MARK,
    SYMBOL_TO_ID,
    SYMBOLS,
    VOCAB_SIZE,
    TextCleaner,
    find_oov_symbols,
    verify_sindhi_symbol_coverage,
)

__all__ = [
    "NASAL_MARK",
    "SYMBOLS",
    "SYMBOL_TO_ID",
    "VOCAB_SIZE",
    "SindhiG2P",
    "TextCleaner",
    "canonicalize_unicode",
    "expand_numbers",
    "find_oov_symbols",
    "int_to_sindhi",
    "normalize_sindhi_text",
    "verify_sindhi_symbol_coverage",
]
