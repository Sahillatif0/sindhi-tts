"""Perso-Arabic Sindhi Grapheme-to-Phoneme (G2P) converter targeting StyleTTS2 IPA.

Features:
- Full coverage of all 52 Perso-Arabic Sindhi letters including implosives
  (ٻ ɓ, ڄ ʄ, ڏ ɗ, ڳ ɠ), retroflexes (ٽ ʈ, ٺ ʈʰ, ڊ ɖ, ڍ ɖʱ, ڻ ɳ, ڙ ɽ),
  aspirates (ڀ bʱ, ٿ tʰ, ڇ ʧʰ, ڌ dʱ, ڦ pʰ, ک kʰ), and digraph aspirates
  (جھ ʤʱ, گھ ɡʱ, مھ mʱ, نھ nʱ, لھ lʱ, رھ rʱ, وھ ʋʱ, ڻھ ɳʱ, ڙھ ɽʱ).
- Honors explicit Arabic/Sindhi diacritics (اِعراب) when supplied in input text.
- Uses a high-frequency Sindhi pronunciation lexicon (+ optional external lexicon)
  before falling back to contextual phonological rules.
- Guarantees 100% in-vocabulary output for StyleTTS2's locked 178-token IPA table.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

from sindhi_tts.text.lexicon import SINDHI_LEXICON, load_custom_lexicon
from sindhi_tts.text.normalizer import DIACRITICS_RE, normalize_sindhi_text
from sindhi_tts.text.symbols import NASAL_MARK, SYMBOL_TO_ID, TextCleaner

# Arabic/Sindhi combining marks
_ZABAR = "\u064E"       # َ -> /ə/
_ZER = "\u0650"         # ِ -> /ɪ/
_PESH = "\u064F"        # ُ -> /ʊ/
_SHADDA = "\u0651"      # ّ -> gemination
_SUKUN = "\u0652"       # ْ -> no inherent vowel
_KHARI_ZABAR = "\u0670" # ٰ -> /ɑː/
_TANWIN_AN = "\u064B"   # ً -> /ən/
_TANWIN_IN = "\u064D"   # ٍ -> /ɪn/
_TANWIN_UN = "\u064C"   # ٌ -> /ʊn/

_ALL_DIACRITICS = {
    _ZABAR, _ZER, _PESH, _SHADDA, _SUKUN, _KHARI_ZABAR,
    _TANWIN_AN, _TANWIN_IN, _TANWIN_UN,
}

# Single-character Perso-Arabic Sindhi consonant -> IPA map
CONSONANT_MAP: Dict[str, str] = {
    "ب": "b",
    "ٻ": "ɓ",      # bilabial implosive
    "پ": "p",
    "ڀ": "bʱ",     # breathy bilabial
    "ت": "t",
    "ٿ": "tʰ",     # aspirated dental
    "ٽ": "ʈ",      # retroflex stop
    "ٺ": "ʈʰ",     # aspirated retroflex
    "ث": "s",
    "ج": "ʤ",
    "ڄ": "ʄ",      # palatal implosive
    "ڃ": "ɲ",      # palatal nasal
    "چ": "ʧ",
    "ڇ": "ʧʰ",     # aspirated affricate
    "ح": "h",
    "خ": "x",
    "د": "d",
    "ڌ": "dʱ",     # breathy dental
    "ڏ": "ɗ",      # alveolar/dental implosive
    "ڊ": "ɖ",      # retroflex voiced stop
    "ڍ": "ɖʱ",     # breathy retroflex
    "ذ": "z",
    "ر": "r",
    "ڙ": "ɽ",      # retroflex flap
    "ز": "z",
    "س": "s",
    "ش": "ʃ",
    "ص": "s",
    "ض": "z",
    "ط": "t",
    "ظ": "z",
    "ع": "",       # realized via adjacent vowel in Sindhi
    "غ": "ɣ",
    "ف": "f",
    "ڦ": "pʰ",     # aspirated bilabial
    "ق": "q",
    "ڪ": "k",      # Swash Kaf -> unaspirated /k/
    "ک": "kʰ",     # Keheh -> aspirated /kʰ/
    "گ": "ɡ",
    "ڳ": "ɠ",      # velar implosive
    "ڱ": "ŋ",      # velar nasal
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ڻ": "ɳ",      # retroflex nasal
    "ه": "h",
    "ھ": "h",
}

# Sindhi digraph aspirates formed with Do-Chashmee Heh (ھ) or Heh (ه)
DIGRAPH_ASPIRATES: Dict[str, str] = {
    "ج": "ʤʱ",
    "گ": "ɡʱ",
    "م": "mʱ",
    "ن": "nʱ",
    "ل": "lʱ",
    "ر": "rʱ",
    "ڙ": "ɽʱ",
    "ڻ": "ɳʱ",
    "و": "ʋʱ",
}

# Vowel carrier / glide letters
_VOWEL_LETTERS = {"ا", "آ", "و", "ي", "ئ", "ء"}

# Tokenize normalized text into words vs punctuation/whitespace
_TOKEN_RE = re.compile(r"([\u0600-\u06FF]+|[A-Za-z]+|[,.;:!?—…]+|\s+)")

_IPA_VOWELS = set("ɑəɪiʊueɛoɔ")


def _ends_with_vowel(ipa_parts: List[str]) -> bool:
    if not ipa_parts:
        return False
    last = ipa_parts[-1].rstrip("ː" + NASAL_MARK)
    return bool(last) and last[-1] in _IPA_VOWELS


def _parse_grapheme_units(word: str) -> List[tuple[str, List[str]]]:
    """Split a Perso-Arabic word into (base_char, [diacritics]) units."""
    units: List[tuple[str, List[str]]] = []
    for ch in word:
        if ch in _ALL_DIACRITICS:
            if units:
                units[-1][1].append(ch)
        else:
            units.append((ch, []))
    return units


def _phonemize_sindhi_word_rules(word: str) -> str:
    """Convert a single canonicalized Perso-Arabic Sindhi word to IPA via rules."""
    units = _parse_grapheme_units(word)
    n = len(units)
    if n == 0:
        return ""

    out: List[str] = []
    i = 0

    while i < n:
        ch, diacs = units[i]
        has_shadda = _SHADDA in diacs
        has_sukun = _SUKUN in diacs
        next_ch = units[i + 1][0] if i + 1 < n else ""
        next_diacs = units[i + 1][1] if i + 1 < n else []
        prev_ch = units[i - 1][0] if i > 0 else ""

        # Explicit short vowel from diacritics on current consonant
        explicit_vowel = ""
        if _ZABAR in diacs:
            explicit_vowel = "ə"
        elif _ZER in diacs:
            explicit_vowel = "ɪ"
        elif _PESH in diacs:
            explicit_vowel = "ʊ"
        elif _KHARI_ZABAR in diacs:
            explicit_vowel = "ɑː"
        elif _TANWIN_AN in diacs:
            explicit_vowel = "ən"
        elif _TANWIN_IN in diacs:
            explicit_vowel = "ɪn"
        elif _TANWIN_UN in diacs:
            explicit_vowel = "ʊn"

        # 1. Alif Maddah (آ) -> /ɑː/
        if ch == "آ":
            out.append("ɑː")
            i += 1
            continue

        # 2. Alif (ا)
        if ch == "ا":
            if i == 0:
                if explicit_vowel:
                    # Check if followed by long vowel carrier و or ي
                    if explicit_vowel == "ʊ" and next_ch == "و":
                        out.append("uː")
                        i += 2
                        continue
                    if explicit_vowel == "ɪ" and next_ch == "ي":
                        out.append("iː")
                        i += 2
                        continue
                    if explicit_vowel == "ə" and next_ch == "و":
                        out.append("ɔ")
                        i += 2
                        continue
                    if explicit_vowel == "ə" and next_ch == "ي":
                        out.append("ɛ")
                        i += 2
                        continue
                    out.append(explicit_vowel)
                elif next_ch == "و":
                    out.append("o")
                    i += 2
                    continue
                elif next_ch == "ي":
                    out.append("e")
                    i += 2
                    continue
                else:
                    out.append("ə")
            else:
                out.append("ɑː")
            i += 1
            continue

        # 3. Hamza / Yeh-with-Hamza (ء، ئ)
        if ch in {"ء", "ئ"}:
            if explicit_vowel:
                out.append(explicit_vowel)
            elif ch == "ئ":
                if next_ch == "ي":
                    out.append("iː")
                    i += 2
                    continue
                elif next_ch == "و":
                    out.append("o")
                    i += 2
                    continue
                else:
                    out.append("ɪ")
            i += 1
            continue

        # 4. Noon Ghunna (ں) -> vowel nasalization
        if ch == "ں":
            out.append(NASAL_MARK)
            i += 1
            continue

        # 5. Waw (و) — consonant /ʋ/ vs long vowel /o, uː/ vs digraph وھ (/ʋʱ/)
        if ch == "و":
            if next_ch == "ھ":
                out.append("ʋʱ")
                if not next_diacs and i + 2 < n and units[i + 2][0] not in _VOWEL_LETTERS:
                    out.append("ə")
                i += 2
                continue
            if i == 0 or _ends_with_vowel(out) or explicit_vowel or has_shadda:
                cons = "ʋʋ" if has_shadda else "ʋ"
                out.append(cons)
                if explicit_vowel:
                    out.append(explicit_vowel)
                elif not has_sukun and i + 1 < n and next_ch not in _VOWEL_LETTERS:
                    out.append("ə")
            else:
                # Vocalic و after consonant: /o/ (or /uː/ before final nasal/consonant heuristic)
                out.append("o")
            i += 1
            continue

        # 6. Yeh (ي) — consonant /j/ vs long vowel /iː, e/
        if ch == "ي":
            if i == 0 or (i + 1 < n and next_ch in {"ا", "آ", "و"}) or explicit_vowel or has_shadda:
                cons = "jj" if has_shadda else "j"
                out.append(cons)
                if explicit_vowel:
                    out.append(explicit_vowel)
            else:
                out.append("iː")
            i += 1
            continue

        # 7. Word-final nasalized ن after long vowel (ان، ون، ين) -> nasalization
        if ch == "ن" and i == n - 1 and prev_ch in {"ا", "و", "ي"} and not has_shadda:
            out.append(NASAL_MARK)
            i += 1
            continue

        # 8. Digraph aspirates: C + ھ (or ج/گ + ه at onset/medial)
        if ch in DIGRAPH_ASPIRATES and next_ch == "ھ":
            ipa_c = DIGRAPH_ASPIRATES[ch]
            if has_shadda:
                ipa_c = CONSONANT_MAP.get(ch, "") + ipa_c
            out.append(ipa_c)
            # Check diacritics on the ھ unit
            if _ZABAR in next_diacs:
                out.append("ə")
            elif _ZER in next_diacs:
                out.append("ɪ")
            elif _PESH in next_diacs:
                out.append("ʊ")
            elif _SUKUN not in next_diacs and i + 2 < n and units[i + 2][0] not in _VOWEL_LETTERS:
                if units[i + 2][0] != "ں":
                    out.append("ə")
            i += 2
            continue

        # Also handle ج/گ + ه when used in place of ھ before a vowel or consonant (e.g., گهر -> ɡʱər)
        if ch in {"ج", "گ"} and next_ch == "ه" and i + 1 < n - 1:
            ipa_c = DIGRAPH_ASPIRATES[ch]
            out.append(ipa_c)
            if _ZABAR in next_diacs:
                out.append("ə")
            elif _ZER in next_diacs:
                out.append("ɪ")
            elif _PESH in next_diacs:
                out.append("ʊ")
            elif _SUKUN not in next_diacs and units[i + 2][0] not in _VOWEL_LETTERS:
                out.append("ə")
            i += 2
            continue

        # 9. Word-final ه (Heh)
        if ch == "ه" and i == n - 1 and i > 0:
            if prev_ch == "ه":
                # Word-final هه (e.g., ڏهه، ڇهه، ويهه) -> /h/
                out.append("h")
            elif prev_ch in {"ل", "م", "ن", "ر", "ڙ", "ڻ"}:
                # Breathy final sonorant when written with ه (e.g., ڳالهه)
                out.append("ʱ")
            elif not _ends_with_vowel(out):
                # Final vowel marker ه after consonant (e.g., ٻه، نه، ته) -> /ə/
                out.append("ə")
            else:
                out.append("h")
            i += 1
            continue

        # 10. Standard Sindhi consonant
        ipa_c = CONSONANT_MAP.get(ch)
        if ipa_c is not None:
            if ipa_c:
                out.append(ipa_c + ipa_c if has_shadda else ipa_c)

            # Vowel following consonant
            if explicit_vowel:
                if explicit_vowel == "ə" and next_ch == "ا":
                    out.append("ɑː")
                    i += 2
                    continue
                if explicit_vowel == "ɪ" and next_ch == "ي":
                    out.append("iː")
                    i += 2
                    continue
                if explicit_vowel == "ʊ" and next_ch == "و":
                    out.append("uː")
                    i += 2
                    continue
                if explicit_vowel == "ə" and next_ch == "ي":
                    out.append("ɛ")
                    i += 2
                    continue
                if explicit_vowel == "ə" and next_ch == "و":
                    out.append("ɔ")
                    i += 2
                    continue
                out.append(explicit_vowel)
            elif not has_sukun and ch != "ع":
                # Contextual inherent schwa insertion when unvoweled
                # Insert /ə/ if followed by another consonant (not vowel letter, not nasal mark,
                # not final ه vowel marker, and avoiding over-inserting before homorganic nasal+stop)
                if (
                    i + 1 < n
                    and next_ch not in _VOWEL_LETTERS
                    and next_ch not in {"ں", "ھ"}
                    and not (next_ch == "ه" and i + 1 == n - 1)
                ):
                    # Don't insert schwa inside coda nasal+stop cluster if word already has a vowel
                    is_coda_nasal_cluster = (
                        ch in {"ن", "م"}
                        and i > 0
                        and _ends_with_vowel(out[:-1])
                        and next_ch in {"ت", "د", "ٽ", "ڊ", "ج", "چ", "ڪ", "گ", "پ", "ب", "ڌ", "ڍ", "ڀ", "ٿ"}
                    )
                    if not is_coda_nasal_cluster:
                        out.append("ə")
            i += 1
            continue

        # Unknown char: skip safely
        i += 1

    return "".join(out)


class SindhiG2P:
    """Perso-Arabic Sindhi text -> StyleTTS2-compatible IPA phonemizer."""

    def __init__(
        self,
        custom_lexicon: Dict[str, str] | str | Path | None = None,
    ) -> None:
        self.lexicon: Dict[str, str] = dict(SINDHI_LEXICON)
        if custom_lexicon is not None:
            if isinstance(custom_lexicon, (str, Path)):
                self.lexicon.update(load_custom_lexicon(custom_lexicon))
            else:
                self.lexicon.update(custom_lexicon)
        self.cleaner = TextCleaner()

    def phonemize_word(self, word: str) -> str:
        """Convert one canonicalized Sindhi word to IPA."""
        has_diacritics = bool(DIACRITICS_RE.search(word))
        # If the user supplied explicit diacritics, honor them with the rule engine;
        # otherwise check our verified Sindhi pronunciation lexicon first.
        if not has_diacritics and word in self.lexicon:
            ipa = self.lexicon[word]
        else:
            ipa = _phonemize_sindhi_word_rules(word)
        # Filter strictly to StyleTTS2 symbol table (safety guarantee)
        return "".join(ch for ch in ipa if ch in SYMBOL_TO_ID)

    def phonemize(
        self,
        text: str,
        *,
        normalize: bool = True,
        expand_nums: bool = True,
    ) -> str:
        """Convert Perso-Arabic Sindhi sentence(s) to a StyleTTS2 IPA string."""
        if normalize:
            text = normalize_sindhi_text(
                text,
                expand_nums=expand_nums,
                strip_diacritics=False,
                preserve_punctuation=True,
            )

        pieces: List[str] = []
        for match in _TOKEN_RE.finditer(text):
            tok = match.group(0)
            if tok.isspace():
                pieces.append(" ")
            elif "\u0600" <= tok[0] <= "\u06FF":
                pieces.append(self.phonemize_word(tok))
            elif tok[0].isascii() and tok[0].isalpha():
                # Keep ASCII letters (already in StyleTTS2 vocab) lowercased
                pieces.append(tok.lower())
            else:
                # Punctuation (filter to StyleTTS2 punctuation)
                pieces.append("".join(ch for ch in tok if ch in SYMBOL_TO_ID))

        ipa = re.sub(r"\s+", " ", "".join(pieces)).strip()
        ipa = re.sub(r"\s+([,.;:!?])", r"\1", ipa)
        return ipa

    def text_to_tokens(self, text: str) -> List[int]:
        """Convert raw Perso-Arabic Sindhi text directly into StyleTTS2 token IDs."""
        return self.cleaner(self.phonemize(text))
