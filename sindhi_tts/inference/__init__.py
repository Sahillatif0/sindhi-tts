"""Local GPU + CPU-only ONNX Runtime inference engine for Sindhi StyleTTS2."""

from sindhi_tts.inference.onnx_engine import SindhiTTSOnnx, select_onnx_providers, split_sindhi_sentences

__all__ = ["SindhiTTSOnnx", "select_onnx_providers", "split_sindhi_sentences"]
