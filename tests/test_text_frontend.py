"""Comprehensive tests for Perso-Arabic Sindhi text normalization, numbers, and IPA G2P."""

from sindhi_tts.text import (
    NASAL_MARK,
    SYMBOL_TO_ID,
    VOCAB_SIZE,
    SindhiG2P,
    TextCleaner,
    expand_numbers,
    find_oov_symbols,
    int_to_sindhi,
    normalize_sindhi_text,
    verify_sindhi_symbol_coverage,
)


def test_vocab_matches_styletts2_178():
    assert VOCAB_SIZE == 178
    verify_sindhi_symbol_coverage()
    assert SYMBOL_TO_ID["$"] == 0


def test_kaf_vs_keheh_preserved():
    """ڪ (/k/) and ک (/kʰ/) are distinct Sindhi phonemes and must NEVER merge."""
    norm = normalize_sindhi_text("ڪتاب ۽ کير")
    assert "ڪتاب" in norm
    assert "کير" in norm

    g2p = SindhiG2P()
    assert g2p.phonemize("ڪار").startswith("k")
    assert not g2p.phonemize("ڪار").startswith("kʰ")
    assert g2p.phonemize("کار").startswith("kʰ")


def test_unicode_canonicalization_and_punctuation():
    raw = "سلام،\u200c توهان كئن آھیو؟ 100% سٺو۔"
    norm = normalize_sindhi_text(raw)
    assert "ڪئن" in norm
    assert "آهيو?" in norm
    assert "هڪ سو سيڪڙو" in norm
    assert norm.endswith(".")


def test_urdu_retroflex_canonicalization():
    # Stray Urdu ٹ ڈ ڑ map to Sindhi ٽ ڊ ڙ
    norm = normalize_sindhi_text("ٹ ڈ ڑ")
    assert norm == "ٽ ڊ ڙ"


def test_sindhi_numbers():
    assert int_to_sindhi(0) == "ٻڙي"
    assert int_to_sindhi(2026) == "ٻه هزار ڇويهه"
    assert int_to_sindhi(100000) == "هڪ لک"
    assert int_to_sindhi(10000000) == "هڪ ڪروڙ"
    assert expand_numbers("قيمت 25.5% آهي") == "قيمت پنجويهه ڏهائي پنج سيڪڙو آهي"
    assert expand_numbers("١٢٣") == "هڪ سو ٽيويهه"


def test_all_four_sindhi_implosives():
    g2p = SindhiG2P()
    assert "ɓ" in g2p.phonemize("ٻولي")
    assert "ʄ" in g2p.phonemize("ڄام")
    assert "ɗ" in g2p.phonemize("ڏينهن")
    assert "ɠ" in g2p.phonemize("ڳوٺ")


def test_retroflexes_and_aspirates():
    g2p = SindhiG2P()
    assert "ʈ" in g2p.phonemize("ٽوپي")
    assert "ʈʰ" in g2p.phonemize("ٺاهڻ")
    assert "ɖ" in g2p.phonemize("ڊاڪٽر")
    assert "ɖʱ" in g2p.phonemize("ڍول")
    assert "ɳ" in g2p.phonemize("پاڻي")
    assert "ɽ" in g2p.phonemize("ٻڙي")
    assert "bʱ" in g2p.phonemize("ڀاءُ")
    assert "tʰ" in g2p.phonemize("ٿڌو")
    assert "pʰ" in g2p.phonemize("ڦل")
    assert "dʱ" in g2p.phonemize("ڌرتي")
    assert "ʧʰ" in g2p.phonemize("ڇوڪرو")
    assert "ɲ" in g2p.phonemize("وڃڻ")
    assert "ŋ" in g2p.phonemize("سڱ")


def test_digraph_aspirates():
    g2p = SindhiG2P()
    assert g2p.phonemize("گھر").startswith("ɡʱ")
    assert g2p.phonemize("جھنڊو").startswith("ʤʱ")
    assert "mʱ" in g2p.phonemize("مھل")


def test_explicit_diacritics_honored():
    g2p = SindhiG2P()
    # Explicit zabar vs zer vs pesh changes short vowel output
    ipa_a = g2p.phonemize("بَند")
    ipa_i = g2p.phonemize("بِند")
    ipa_u = g2p.phonemize("بُند")
    assert "ə" in ipa_a
    assert "ɪ" in ipa_i
    assert "ʊ" in ipa_u
    assert ipa_a != ipa_i != ipa_u


def test_sentence_zero_oov_and_tokenization():
    g2p = SindhiG2P()
    cleaner = TextCleaner()
    sentences = [
        "سلام، توهان ڪيئن آهيو؟",
        "سنڌي ٻولي 2026 ۾ 100% مقامي آواز سان ڳالهائي سگهي ٿي۔",
        "ٻار ڄامشورو کان ڏوڪري ۽ ڳڙهي ياسين ويا۔",
        "گهر ۾ پاڻي، کير، ۽ ڦل موجود آهن!",
    ]
    for s in sentences:
        ipa = g2p.phonemize(s)
        assert ipa, f"Empty IPA for: {s}"
        assert find_oov_symbols(ipa) == [], f"OOV symbols in: {ipa}"
        tokens = cleaner(ipa)
        assert len(tokens) == len(ipa)
        assert all(0 <= t < VOCAB_SIZE for t in tokens)

    # Verify nasalization marker is emitted on nasalized words
    assert NASAL_MARK in g2p.phonemize("۾")
    assert NASAL_MARK in g2p.phonemize("آهيان")
