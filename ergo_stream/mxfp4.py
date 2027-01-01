"""MXFP4 (OCP microscaling FP4) decoding, as used by the Ergo checkpoints.

Format, matching vLLM's triton_kernels reference (upcast_from_mxfp_torch):
  * values are FP4 E2M1, two per byte: the even element in the low nibble, the odd one in the high nibble
  * every 32 consecutive values along the last axis share one E8M0 scale byte s, meaning 2**(s - 127)
  * decoding multiplies in float32 and then rounds to the target dtype
"""

from __future__ import annotations

import torch

BLOCK = 32
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_LUTS: dict[torch.device, torch.Tensor] = {}


def _lut(device: torch.device) -> torch.Tensor:
    lut = _LUTS.get(device)
    if lut is None:
        base = torch.tensor(_E2M1, dtype=torch.float32)
        lut = _LUTS[device] = torch.cat([base, -base]).to(device)
    return lut


def dequantize(blocks: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """blocks: uint8 [..., K/2], scales: uint8 [..., K/32] -> dtype [..., K]."""
    assert blocks.dtype == torch.uint8 and scales.dtype == torch.uint8
    K = blocks.shape[-1] * 2
    assert scales.shape[-1] * BLOCK == K, (blocks.shape, scales.shape)
    lut = _lut(blocks.device)
    b = blocks.to(torch.int32)
    vals = torch.stack([lut[b & 0xF], lut[(b >> 4) & 0xF]], dim=-1).view(*blocks.shape[:-1], K // BLOCK, BLOCK)
    scale = (scales.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    return (vals * scale).view(*blocks.shape[:-1], K).to(dtype)
