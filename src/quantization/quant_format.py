"""
Single source of truth for the AutoMix-VLM weight quantization format.
The profiler, the exporter, and the runtime layer all call these functions,
so simulated errors, stored tensors, and inference results stay identical.

Format (asymmetric min-max, along in_features):
    W ~= (q - zero) * scale
    q:     uint8 integers in [0, 2**bits - 1], shape (out_features, in_features)
    scale: float16, one per group, shape (out_features, n_groups)
    zero:  uint8, one per group, shape (out_features, n_groups)
    4-bit q is packed two values per byte along in_features (even column in the low nibble).
"""

from typing import Tuple

import torch

FORMAT_VERSION = "asym_minmax_v1"
SUPPORTED_BITS = (4, 8)
SCALE_DTYPE = torch.float16
_SCALE_MIN = torch.finfo(SCALE_DTYPE).tiny


def resolve_group_len(group_size: int, in_features: int) -> int:
    """Map the config value to the real group length (0 means one group per output channel)."""
    return in_features if group_size == 0 else group_size


def is_valid(bits: int, group_size: int, in_features: int) -> bool:
    """Whether (bits, group_size) can be applied to a layer with this input width."""
    if bits == 16:
        return group_size == 0
    if bits not in SUPPORTED_BITS or group_size < 0:
        return False
    return in_features % resolve_group_len(group_size, in_features) == 0


def quantize(weight: torch.Tensor, bits: int, group_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Quantize a 2D linear weight.

    Returns:
        (q, scale, zero) as described in the module docstring.

    Raises:
        ValueError: If the candidate is not valid for this weight shape.
    """
    out_features, in_features = weight.shape
    if not is_valid(bits, group_size, in_features) or bits == 16:
        raise ValueError(
            f"Invalid quantization candidate bits={bits}, group_size={group_size} "
            f"for in_features={in_features}."
        )

    group_len = resolve_group_len(group_size, in_features)
    qmax = 2**bits - 1
    w = weight.float().reshape(out_features, in_features // group_len, group_len)
    w_min = w.amin(dim=-1)
    w_max = w.amax(dim=-1)

    # The stored FP16 scale is the one used to compute q, so every path dequantizes identically.
    scale = ((w_max - w_min) / qmax).clamp(min=_SCALE_MIN).to(SCALE_DTYPE)
    scale_f = scale.float()
    zero = torch.round(-w_min / scale_f).clamp(0, qmax)
    q = torch.clamp(torch.round(w / scale_f[..., None]) + zero[..., None], 0, qmax)
    return (
        q.to(torch.uint8).reshape(out_features, in_features),
        scale,
        zero.to(torch.uint8),
    )


def dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    group_len: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Reconstruct weights (rows, in_features) in ``dtype`` from unpacked q and per-group parameters."""
    rows, in_features = q.shape
    q_g = q.to(dtype).reshape(rows, in_features // group_len, group_len)
    w = (q_g - zero.to(dtype)[..., None]) * scale.to(dtype)[..., None]
    return w.reshape(rows, in_features)


def pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unpacked uint8 q for storage. 8-bit is stored as is."""
    if bits == 8:
        return q.contiguous()
    if q.shape[1] % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def unpack(packed: torch.Tensor, bits: int, in_features: int) -> torch.Tensor:
    """Inverse of ``pack``."""
    if bits == 8:
        return packed
    low = packed & 0x0F
    high = packed >> 4
    return torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1)[:, :in_features]


def packed_columns(bits: int, in_features: int) -> int:
    """Number of uint8 columns per output channel after packing."""
    return (in_features * bits + 7) // 8


def storage_bytes(bits: int, group_size: int, in_features: int, out_features: int) -> int:
    """
    Bytes used by one layer's weight under a candidate (bias excluded).
    Invalid candidates return 0, matching the sensitivity template convention.
    """
    if not is_valid(bits, group_size, in_features):
        return 0
    if bits == 16:
        return out_features * in_features * 2
    n_groups = in_features // resolve_group_len(group_size, in_features)
    scale_bytes = torch.finfo(SCALE_DTYPE).bits // 8
    return out_features * packed_columns(bits, in_features) + out_features * n_groups * (scale_bytes + 1)
