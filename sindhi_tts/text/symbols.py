"""Locked StyleTTS2-compatible IPA symbol table (178 tokens).

Indices 0..177 match `yl4579/StyleTTS2/text_utils.py` verbatim so we can
warm-start from pretrained StyleTTS2 and Multilingual PL-BERT checkpoints
without resizing the token embedding table.

Sindhi-specific IPA inventory verification:
- Implosives: ɓ (ٻ), ʄ (ڄ), ɗ (ڏ), ɠ (ڳ) -> all present in _LETTERS_IPA
- Retroflexes: ʈ (ٽ), ɖ (ڊ), ɳ (ڻ), ɽ (ڙ) -> all present in _LETTERS_IPA
- Palatal / velar nasals: ɲ (ڃ), ŋ (ڱ) -> all present in _LETTERS_IPA
- Aspiration / breathy voice: ʰ, ʱ -> both present in _LETTERS_IPA
- Affricates: ʧ (چ), ʤ (ج) -> both present in _LETTERS_IPA
- Vowel nasalization marker: ɴ (unused as a consonant in Sindhi; follows vowel)
"""

from __future__ import annotations

from typing import Dict, List

_PAD = "$"
_PUNCTUATION = ';:,.!?¡¿—…"«»“” '
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_LETTERS_IPA = (
    "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
)

# Dedicated nasalization marker already inside StyleTTS2's 178-token table
NASAL_MARK = "ɴ"

SYMBOLS: List[str] = [_PAD] + list(_PUNCTUATION) + list(_LETTERS) + list(_LETTERS_IPA)

# Preserve exact StyleTTS2 dict construction (later duplicate char overwrites index if any,
# matching yl4579/StyleTTS2/text_utils.py)
SYMBOL_TO_ID: Dict[str, int] = {symbol: idx for idx, symbol in enumerate(SYMBOLS)}
ID_TO_SYMBOL: Dict[int, str] = {idx: symbol for idx, symbol in enumerate(SYMBOLS)}

VOCAB_SIZE: int = len(SYMBOLS)

# Required Sindhi IPA symbols that MUST exist in SYMBOL_TO_ID
REQUIRED_SINDHI_IPA = (
    "b", "ɓ", "p", "t", "ʈ", "d", "ɗ", "ɖ", "k", "ɡ", "ɠ", "q",
    "ʧ", "ʤ", "ʄ", "f", "s", "z", "ʃ", "x", "ɣ", "h", "ɦ",
    "m", "n", "ɳ", "ɲ", "ŋ", "r", "ɽ", "l", "ʋ", "j",
    "ʰ", "ʱ", "ː", "ˈ", "ˌ", NASAL_MARK,
    "ɑ", "ə", "ɪ", "i", "ʊ", "u", "e", "ɛ", "o", "ɔ",
)


class TextCleaner:
    """Drop-in replacement for StyleTTS2's TextCleaner."""

    def __init__(self, word_index_dictionary: Dict[str, int] | None = None) -> None:
        self.word_index_dictionary = (
            SYMBOL_TO_ID if word_index_dictionary is None else word_index_dictionary
        )

    def __call__(self, text: str) -> List[int]:
        indexes: List[int] = []
        for char in text:
            idx = self.word_index_dictionary.get(char)
            if idx is not None:
                indexes.append(idx)
        return indexes


def find_oov_symbols(ipa_text: str) -> List[str]:
    """Return any characters in an IPA string that are missing from SYMBOL_TO_ID."""
    return sorted({ch for ch in ipa_text if ch not in SYMBOL_TO_ID})


def verify_sindhi_symbol_coverage() -> None:
    """Raise ValueError if any required Sindhi IPA symbol is absent."""
    missing = [s for s in REQUIRED_SINDHI_IPA if s not in SYMBOL_TO_ID]
    if missing:
        raise ValueError(f"Missing required Sindhi IPA symbols in vocab: {missing}")
