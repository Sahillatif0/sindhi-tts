"""Tests for Devanagari Sindhi -> IPA G2P and Perso-Arabic lexicon harvesting."""

from sindhi_tts.text.devanagari_g2p import (
    devanagari_to_ipa,
    devanagari_word_to_ipa,
    harvest_lexicon_from_parallel,
)
from sindhi_tts.text.symbols import NASAL_MARK, find_oov_symbols


def test_devanagari_implosives_and_vowels():
    # Unicode dedicated implosives ॿ (ɓ), ॼ (ʄ), ॾ (ɗ), ॻ (ɠ)
    assert "ɓ" in devanagari_word_to_ipa("\u097fोली")
    assert "ʄ" in devanagari_word_to_ipa("\u097cाम")
    assert "ɗ" in devanagari_word_to_ipa("\u097eींहं")
    assert "ɠ" in devanagari_word_to_ipa("\u097bोठ")

    # Anudatta-encoded implosives (ब॒ ज॒ ड॒ ग॒)
    assert "ɓ" in devanagari_word_to_ipa("ब\u0952ोली")
    assert "ɠ" in devanagari_word_to_ipa("ग\u0952ोठ")


def test_devanagari_short_vowels_and_nasalization():
    assert devanagari_word_to_ipa("सिंधी") == f"sɪ{NASAL_MARK}dʱiː"
    assert devanagari_word_to_ipa("किताब") == "kɪtɑːb"
    assert find_oov_symbols(devanagari_to_ipa("सिंधी \u097fोली।")) == []


def test_harvest_lexicon_from_parallel():
    pairs = [
        ("سنڌي ٻولي", "सिंधी \u097fोली"),
        ("ڪتاب پاڻي", "किताब पाणी"),
    ]
    lex = harvest_lexicon_from_parallel(pairs)
    assert lex["سنڌي"] == f"sɪ{NASAL_MARK}dʱiː"
    assert lex["ڪتاب"] == "kɪtɑːb"
    assert "ɓ" in lex["ٻولي"]
    assert "ɳ" in lex["پاڻي"]
