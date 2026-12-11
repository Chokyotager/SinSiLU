"""SinSiLU: Bounded Periodic Gated Activation for Transformer FFNs.

SinSiLU(u, v) = sin(u) * SiLU(v)

Drop-in iso-parameter replacement for SwiGLU(u, v) = SiLU(u) * v that caps the
multiplicative gate in [-1, 1] without tanh saturation, suppressing FFN
activation outliers and improving static INT8 quantisation stability.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinsilu(u: torch.Tensor, v: torch.Tensor, *, fp32_gate: bool = True) -> torch.Tensor:
    """Elementwise SinSiLU gated activation: sin(u) * SiLU(v).

    Args:
        u: Gate pre-activation tensor.
        v: Value pre-activation tensor (same shape as ``u``).
        fp32_gate: Evaluate ``sin`` and ``silu`` in FP32 before casting back to
            the input dtype (recommended under FP16/BF16 AMP).
    """
    if fp32_gate and u.dtype != torch.float32:
        orig_dtype = u.dtype
        return (torch.sin(u.float()) * F.silu(v.float())).to(orig_dtype)
    return torch.sin(u) * F.silu(v)


class SinSiLU(nn.Module):
    """Module wrapper for ``SinSiLU(u, v) = sin(u) * SiLU(v)``.

    Accepts either two separate tensors ``(u, v)`` or a single tensor of shape
    ``(..., 2 * d_ff)`` which is split along the last dimension.
    """

    def __init__(self, fp32_gate: bool = True) -> None:
        super().__init__()
        self.fp32_gate = fp32_gate

    def forward(self, u: torch.Tensor, v: torch.Tensor | None = None) -> torch.Tensor:
        if v is None:
            u, v = u.chunk(2, dim=-1)
        return sinsilu(u, v, fp32_gate=self.fp32_gate)


class SinSiLUFFN(nn.Module):
    """Iso-parameter Transformer FFN using SinSiLU gating.

    Matches the parameter count and layout of a standard SwiGLU FFN:
    ``w_down(sin(w_gate(x)) * SiLU(w_up(x)))``.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        *,
        bias: bool = False,
        fp32_gate: bool = True,
    ) -> None:
        super().__init__()
        if d_ff is None:
            # Standard 8/3 * d_model rounded to a multiple of 64 (matches SwiGLU)
            d_ff = int(((8 * d_model) / 3 + 63) // 64 * 64)
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.act = SinSiLU(fp32_gate=fp32_gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.act(self.w_gate(x), self.w_up(x)))
