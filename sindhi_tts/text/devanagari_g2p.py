"""Devanagari Sindhi -> StyleTTS2 IPA converter & Perso-Arabic lexicon harvester.

Because Devanagari writes all short vowels explicitly (अ/इ/उ/ा/ि/ी/ु/ू/े/ै/ो/ौ)
while Perso-Arabic Sindhi omits short vowels, aligning Devanagari + Perso-Arabic
parallel transcripts (such as AI4Bharat Rasa Sindhi) lets us:
  1. Generate near-100% vowel-accurate IPA during training data prep, AND
  2. Automatically harvest a large Perso-Arabic -> IPA pronunciation lexicon for
     unvoweled Perso-Arabic inference.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from sindhi_tts.text.normalizer import normalize_sindhi_text
from sindhi_tts.text.symbols import NASAL_MARK, SYMBOL_TO_ID

_VIRAMA = "\u094D"        # ्
_NUKTA = "\u093C"         # ़
_ANUDATTA = "\u0952"      # ॒ (often used in Sindhi Devanagari to mark implosives: ब॒ ज॒ ड॒ ग॒)
_CHANDRABINDU = "\u0901"  # ँ
_ANUSVARA = "\u0902"      # ं
_VISARGA = "\u0903"       # ः

# Independent vowels
_INDEPENDENT_VOWELS: Dict[str, str] = {
    "अ": "ə",
    "आ": "ɑː",
    "इ": "ɪ",
    "ई": "iː",
    "उ": "ʊ",
    "ऊ": "uː",
    "ऋ": "rɪ",
    "ए": "e",
    "ऐ": "ɛ",
    "ओ": "o",
    "औ": "ɔ",
    "ऑ": "ɔ",
    "ऍ": "ɛ",
}

# Dependent vowel signs (matras)
_MATRAS: Dict[str, str] = {
    "ा": "ɑː",
    "ि": "ɪ",
    "ी": "iː",
    "ु": "ʊ",
    "ू": "uː",
    "ृ": "rɪ",
    "े": "e",
    "ै": "ɛ",
    "ो": "o",
    "ौ": "ɔ",
    "ॉ": "ɔ",
    "ॅ": "ɛ",
}

# Standard + Sindhi Devanagari consonants
_CONSONANTS: Dict[str, str] = {
    "क": "k",
    "ख": "kʰ",
    "ग": "ɡ",
    "घ": "ɡʱ",
    "ङ": "ŋ",
    "च": "ʧ",
    "छ": "ʧʰ",
    "ज": "ʤ",
    "झ": "ʤʱ",
    "ञ": "ɲ",
    "ट": "ʈ",
    "ठ": "ʈʰ",
    "ड": "ɖ",
    "ढ": "ɖʱ",
    "ण": "ɳ",
    "त": "t",
    "थ": "tʰ",
    "द": "d",
    "ध": "dʱ",
    "न": "n",
    "प": "p",
    "फ": "pʰ",
    "ब": "b",
    "भ": "bʱ",
    "म": "m",
    "य": "j",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "ʋ",
    "श": "ʃ",
    "ष": "ʃ",
    "स": "s",
    "ह": "h",
    # Dedicated Unicode Sindhi implosives
    "\u097B": "ɠ",  # ॻ (Sindhi Gga)
    "\u097C": "ʄ",  # ॼ (Sindhi Jja)
    "\u097E": "ɗ",  # ॾ (Sindhi Ddda)
    "\u097F": "ɓ",  # ॿ (Sindhi Bba)
}

# Consonant + Nukta (़) overrides
_NUKTA_CONSONANTS: Dict[str, str] = {
    "क": "q",
    "ख": "x",
    "ग": "ɣ",
    "ज": "z",
    "ड": "ɽ",
    "ढ": "ɽʱ",
    "फ": "f",
    "य": "j",
}

# Consonant + Anudatta (॒) implosives (alternate encoding used in Sindhi corpora)
_IMPLOSIVE_ANUDATTA: Dict[str, str] = {
    "ग": "ɠ",
    "ज": "ʄ",
    "ड": "ɗ",
    "ब": "ɓ",
}

_DEV_TOKEN_RE = re.compile(r"([\u0900-\u097F]+|[A-Za-z]+|[,.;:!?—…]+|\s+)")


def devanagari_word_to_ipa(word: str) -> str:
    """Convert one Devanagari Sindhi word to StyleTTS2-compatible IPA."""
    # Decompose precomposed nukta letters (क़ -> क + ़) for uniform handling
    word = unicodedata.normalize("NFD", word)
    # Re-combine nothing except keep sequence flat
    n = len(word)
    out: List[str] = []
    i = 0

    while i < n:
        ch = word[i]

        # Independent vowel
        if ch in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[ch])
            i += 1
            continue

        # Nasalization / visarga
        if ch in {_CHANDRABINDU, _ANUSVARA}:
            out.append(NASAL_MARK)
            i += 1
            continue
        if ch == _VISARGA:
            out.append("h")
            i += 1
            continue

        # Consonant
        if ch in _CONSONANTS:
            ipa_c = _CONSONANTS[ch]
            j = i + 1

            # Check nukta or anudatta modifier immediately after consonant
            while j < n and word[j] in {_NUKTA, _ANUDATTA}:
                if word[j] == _NUKTA and ch in _NUKTA_CONSONANTS:
                    ipa_c = _NUKTA_CONSONANTS[ch]
                elif word[j] == _ANUDATTA and ch in _IMPLOSIVE_ANUDATTA:
                    ipa_c = _IMPLOSIVE_ANUDATTA[ch]
                j += 1

            out.append(ipa_c)

            # Check virama (suppresses inherent schwa) or explicit matra
            if j < n and word[j] == _VIRAMA:
                i = j + 1
                continue
            if j < n and word[j] in _MATRAS:
                out.append(_MATRAS[word[j]])
                i = j + 1
                continue

            # Inherent schwa /ə/: keep medially (unless final consonant of polysyllabic word)
            is_last_sound = j >= n or (j == n - 1 and word[j] in {_CHANDRABINDU, _ANUSVARA})
            if not is_last_sound or len(out) == 1:
                out.append("ə")
            i = j
            continue

        i += 1

    ipa = "".join(out)
    return "".join(c for c in ipa if c in SYMBOL_TO_ID)


def devanagari_to_ipa(text: str) -> str:
    """Convert a Devanagari Sindhi sentence to StyleTTS2-compatible IPA."""
    text = text.replace("।", ".").replace("॥", ".")
    pieces: List[str] = []
    for m in _DEV_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok.isspace():
            pieces.append(" ")
        elif "\u0900" <= tok[0] <= "\u097F":
            pieces.append(devanagari_word_to_ipa(tok))
        elif tok[0].isascii() and tok[0].isalpha():
            pieces.append(tok.lower())
        else:
            pieces.append("".join(c for c in tok if c in SYMBOL_TO_ID))
    ipa = re.sub(r"\s+", " ", "".join(pieces)).strip()
    ipa = re.sub(r"\s+([,.;:!?])", r"\1", ipa)
    return ipa


def harvest_lexicon_from_parallel(
    pairs: Iterable[Tuple[str, str]],
    *,
    min_count: int = 1,
) -> Dict[str, str]:
    """Build a Perso-Arabic -> IPA lexicon from aligned (perso_arabic, devanagari) sentences.

    Only aligns sentence pairs with identical word counts to guarantee high-precision
    1-to-1 word alignment, picking the most frequent Devanagari-derived IPA per word.
    """
    word_ipa_votes: Dict[str, Counter[str]] = defaultdict(Counter)

    for pa_text, dev_text in pairs:
        pa_norm = normalize_sindhi_text(pa_text, expand_nums=False, preserve_punctuation=False)
        dev_clean = re.sub(r"[।॥,.;:!?—…\"'()\[\]{}]", " ", str(dev_text))
        pa_words = [w for w in pa_norm.split() if any("\u0600" <= c <= "\u06FF" for c in w)]
        dev_words = [w for w in dev_clean.split() if any("\u0900" <= c <= "\u097F" for c in w)]
        if len(pa_words) != len(dev_words) or not pa_words:
            continue
        for pa_w, dev_w in zip(pa_words, dev_words):
            ipa = devanagari_word_to_ipa(dev_w)
            if ipa:
                word_ipa_votes[pa_w][ipa] += 1

    lexicon: Dict[str, str] = {}
    for pa_w, counter in word_ipa_votes.items():
        ipa, count = counter.most_common(1)[0]
        if count >= min_count:
            lexicon[pa_w] = ipa
    return lexicon
