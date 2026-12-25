"""Perso-Arabic Sindhi Unicode canonicalizer and TTS text normalizer.

Design principles for TTS (unlike ASR):
1. Preserve sentence/clause punctuation (converted to canonical ASCII punctuation
   present in StyleTTS2's symbol table: , . ; : ! ? —) for natural prosody.
2. Strictly preserve all 52 Sindhi letters, ESPECIALLY keeping `ڪ` (U+06AA, /k/)
   distinct from `ک` (U+06A9, /kʰ/), and keeping `ھ` (U+06BE) distinct from `ه`
   (U+0647) when it forms Sindhi digraph aspirates (جھ، گھ، مھ، نھ، لھ، رھ، وھ).
3. Preserve optional short-vowel diacritics (اِعراب) by default so explicit
   diacritics guide pronunciation in G2P.
"""

from __future__ import annotations

import re
import unicodedata

from sindhi_tts.text.numbers import expand_numbers

# Arabic/Urdu/Presentation-form variants -> Canonical Perso-Arabic Sindhi
_CHAR_CANONICAL_MAP: dict[str, str] = {
    # Kaf: Arabic Kaf (U+0643) -> Swash Kaf (U+06AA, /k/).
    # NEVER map Keheh ک (U+06A9, /kʰ/) to ڪ!
    "\u0643": "\u06AA",  # ك -> ڪ
    # Stray Urdu retroflexes -> canonical Sindhi retroflexes
    "\u0679": "\u067D",  # ٹ -> ٽ (/ʈ/)
    "\u0688": "\u068A",  # ڈ -> ڊ (/ɖ/)
    "\u0691": "\u0699",  # ڑ -> ڙ (/ɽ/)
    # Yeh variants -> Arabic Yeh ي (U+064A) standard in Sindhi Perso-Arabic
    "\u06CC": "\u064A",  # ی (Farsi/Urdu Yeh) -> ي
    "\u06CD": "\u064A",  # ۍ -> ي
    "\u0649": "\u064A",  # ى (Alef Maksura) -> ي
    "\u06D2": "\u064A",  # ے (Bari Yeh) -> ي
    "\u06D3": "\u064A",  # ۓ -> ي
    # Heh variants -> ه (U+0647), keeping ھ (U+06BE) for digraph aspirates
    "\u06C1": "\u0647",  # ہ (Heh Goal) -> ه
    "\u06C2": "\u0647",  # ۂ -> ه
    "\u06C0": "\u0647",  # ۀ -> ه
    "\u06C3": "\u0647",  # ۃ -> ه
    "\u06D5": "\u0647",  # ە -> ه
    "\u0629": "\u062A",  # ة (Teh Marbuta in Arabic loans) -> ت
    # Alef variants
    "\u0623": "\u0627",  # أ -> ا
    "\u0625": "\u0627",  # إ -> ا
    "\u0671": "\u0627",  # ٱ -> ا
    # Noon ghunna (Urdu ں) -> ن + nasal handled in G2P; keep ں distinct or normalize?
    # Keeping ں (U+06BA) allows G2P to emit explicit nasalization!
    # Waw with hamza
    "\u0624": "\u0648",  # ؤ -> و
    # Standardize Sindhi ligatures to full words so G2P handles them cleanly
    "\u06FD": "۽",       # Sindhi sign ampersand (already ۽)
    "\u06FE": "۾",       # Sindhi postposition men (already ۾)
    # Sindhi / Urdu / Arabic punctuation -> StyleTTS2 punctuation symbols
    "\u06D4": ".",       # ۔ (Arabic full stop) -> .
    "\u060C": ",",       # ، (Arabic comma) -> ,
    "\u061B": ";",       # ؛ (Arabic semicolon) -> ;
    "\u061F": "?",       # ؟ (Arabic question mark) -> ?
    "\u0964": ".",       # । (Devanagari danda, occasional leak) -> .
    "\u0965": ".",       # ॥ -> .
    "\u2013": "—",       # en-dash -> em-dash
    "\u2014": "—",       # em-dash
    "\u2026": "…",       # ellipsis
}

_CANONICAL_TABLE = str.maketrans(_CHAR_CANONICAL_MAP)

# Zero-width formatting / tatweel / bidi marks to strip
_STRIP_INVISIBLE_RE = re.compile(
    r"[\u0640\u200B\u200C\u200D\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]"
)

# Arabic/Sindhi combining diacritics (اِعراب)
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")

# Common Sindhi abbreviations & currency symbols
_ABBREV_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)ڊاڪٽر\.?"), "ڊاڪٽر"),
    (re.compile(r"(?<!\w)پروفيسر\.?"), "پروفيسر"),
    (re.compile(r"(?<!\w)Rs\.?\s*", re.IGNORECASE), "رپيا "),
    (re.compile(r"(?<!\w)PKR\s*", re.IGNORECASE), "رپيا "),
    (re.compile(r"₹\s*"), "رپيا "),
    (re.compile(r"\$\s*"), "ڊالر "),
    (re.compile(r"€\s*"), "يورو "),
    (re.compile(r"&"), " ۽ "),
]

_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_MULTI_PUNCT_RE = re.compile(r"([,.;:!?])\1+")
# Do-Chashmee Heh (ھ) is a digraph aspirate marker only after these Sindhi letters;
# elsewhere (e.g., آھیو -> آهيو) it is a keyboard variant of regular ه (/h/).
_NON_DIGRAPH_HEH_RE = re.compile(r"(?<![جگمنلرڙڻو])\u06BE")


def canonicalize_unicode(text: str) -> str:
    """Apply NFKC/NFC safe cleanup and map Perso-Arabic variants to canonical Sindhi."""
    # First normalize presentation forms (e.g., U+FB50..U+FDFF, U+FE70..U+FEFF) using NFKC,
    # then re-compose with NFC so آ (U+0622) stays composed.
    text = unicodedata.normalize("NFKC", str(text))
    text = unicodedata.normalize("NFC", text)
    text = _STRIP_INVISIBLE_RE.sub("", text)
    text = text.translate(_CANONICAL_TABLE)
    text = _NON_DIGRAPH_HEH_RE.sub("\u0647", text)
    return text


def normalize_sindhi_text(
    text: str,
    *,
    expand_nums: bool = True,
    strip_diacritics: bool = False,
    preserve_punctuation: bool = True,
) -> str:
    """Full Perso-Arabic Sindhi TTS text normalization pipeline.

    Args:
        text: Raw Perso-Arabic Sindhi input string.
        expand_nums: Expand Western/Arabic/Sindhi numbers and percentages to words.
        strip_diacritics: Remove Arabic short-vowel marks (False recommended for TTS
            so explicit diacritics disambiguate homographs in G2P).
        preserve_punctuation: Keep StyleTTS2 prosodic punctuation (True for TTS).
    """
    text = canonicalize_unicode(text)

    for pattern, repl in _ABBREV_PATTERNS:
        text = pattern.sub(repl, text)

    if expand_nums:
        text = expand_numbers(text)

    if strip_diacritics:
        text = DIACRITICS_RE.sub("", text)

    if not preserve_punctuation:
        text = re.sub(r"[,.;:!?—…\"'()\[\]{}«»“”]", " ", text)
    else:
        # Remove brackets/parentheses that StyleTTS2 does not model directly
        text = re.sub(r"[()\[\]{}]", " ", text)
        text = _MULTI_PUNCT_RE.sub(r"\1", text)
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)

    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text
