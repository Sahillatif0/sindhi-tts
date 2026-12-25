"""Tests for ONNX provider selection, Sindhi sentence splitting, and CLI."""

from sindhi_tts.cli import main as cli_main
from sindhi_tts.inference.onnx_engine import select_onnx_providers, split_sindhi_sentences


def test_select_onnx_providers_gpu_and_cpu():
    # Auto selects CUDA first when present, with CPU fallback
    assert select_onnx_providers("auto", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    # Auto selects DirectML on Windows GPU
    assert select_onnx_providers("auto", ["DmlExecutionProvider", "CPUExecutionProvider"]) == [
        "DmlExecutionProvider",
        "CPUExecutionProvider",
    ]
    # Explicit CPU mode always uses CPU only
    assert select_onnx_providers("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]
    # Graceful fallback when CUDA requested on CPU-only machine
    assert select_onnx_providers("cuda", ["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_split_sindhi_sentences():
    text = "سلام، توهان ڪيئن آهيو؟ سنڌي ٻولي تمام سٺي آهي۔ 2026 ۾ نئون آواز!"
    chunks = split_sindhi_sentences(text)
    assert len(chunks) == 3
    assert chunks[0].endswith("?")
    assert chunks[1].endswith(".")
    assert "ٻه هزار ڇويهه" in chunks[2]


def test_cli_verify_vocab_and_phonemize(capsys):
    assert cli_main(["verify-vocab"]) == 0
    out = capsys.readouterr().out
    assert "178 tokens" in out

    assert cli_main(["phonemize", "سلام، سنڌي ٻولي۔"]) == 0
    ipa_out = capsys.readouterr().out.strip()
    assert "səlɑːm" in ipa_out
    assert "ɓoliː" in ipa_out
