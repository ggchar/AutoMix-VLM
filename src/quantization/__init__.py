"""
Quantization package for AutoMix-VLM.
Provides the packed weight format, the runtime quantized linear layer, and checkpoint export.
"""

from typing import Any

__all__ = ["quantize_vlm_checkpoint", "PackedQuantLinear"]


def __getattr__(name: str) -> Any:
    if name == "quantize_vlm_checkpoint":
        from .model_compressor import quantize_vlm_checkpoint
        return quantize_vlm_checkpoint
    if name == "PackedQuantLinear":
        from .packed_linear import PackedQuantLinear
        return PackedQuantLinear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
