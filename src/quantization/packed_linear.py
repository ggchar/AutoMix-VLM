"""
Hardware-agnostic quantized linear layer for AutoMix-VLM.
Stores packed integers with per-group scale and zero-point, and dequantizes
one block of output channels at a time inside forward.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quantization import quant_format

DEFAULT_ROWS_PER_BLOCK = 1024


class PackedQuantLinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` holding weights in the ``quant_format`` layout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: int,
        bias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        rows_per_block: int = DEFAULT_ROWS_PER_BLOCK,
    ):
        super().__init__()
        if bits == 16 or not quant_format.is_valid(bits, group_size, in_features):
            raise ValueError(
                f"Invalid quantization candidate bits={bits}, group_size={group_size} "
                f"for in_features={in_features}."
            )
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.group_len = quant_format.resolve_group_len(group_size, in_features)
        self.rows_per_block = rows_per_block

        n_groups = in_features // self.group_len
        cols = quant_format.packed_columns(bits, in_features)
        self.register_buffer("q_packed", torch.empty(out_features, cols, dtype=torch.uint8, device=device))
        self.register_buffer("scale", torch.empty(out_features, n_groups, dtype=quant_format.SCALE_DTYPE, device=device))
        self.register_buffer("zero", torch.empty(out_features, n_groups, dtype=torch.uint8, device=device))
        if bias:
            self.register_buffer("bias", torch.empty(out_features, dtype=dtype, device=device))
        else:
            self.bias = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int,
        group_size: int,
        rows_per_block: int = DEFAULT_ROWS_PER_BLOCK,
    ) -> "PackedQuantLinear":
        """Quantize an existing ``nn.Linear``."""
        weight = linear.weight.data
        layer = cls(
            linear.in_features,
            linear.out_features,
            bits,
            group_size,
            bias=linear.bias is not None,
            device=weight.device,
            dtype=weight.dtype,
            rows_per_block=rows_per_block,
        )
        q, scale, zero = quant_format.quantize(weight, bits, group_size)
        layer.q_packed = quant_format.pack(q, bits)
        layer.scale = scale
        layer.zero = zero
        if linear.bias is not None:
            layer.bias = linear.bias.data.detach().clone()
        return layer

    def _dequantize_rows(self, start: int, end: int, dtype: torch.dtype) -> torch.Tensor:
        q = quant_format.unpack(self.q_packed[start:end], self.bits, self.in_features)
        return quant_format.dequantize(q, self.scale[start:end], self.zero[start:end], self.group_len, dtype)

    def dequantized_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Full reconstructed weight, for tests and alignment checks only."""
        target = dtype if dtype is not None else (self.bias.dtype if self.bias is not None else torch.float16)
        return self._dequantize_rows(0, self.out_features, target)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        out = torch.empty(x_2d.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        for start in range(0, self.out_features, self.rows_per_block):
            end = min(start + self.rows_per_block, self.out_features)
            w = self._dequantize_rows(start, end, x.dtype)
            b = self.bias[start:end].to(x.dtype) if self.bias is not None else None
            out[:, start:end] = F.linear(x_2d, w, b)
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}, "
            f"group_len={self.group_len}, bias={self.bias is not None}"
        )
