"""Differentiable RGB to single-channel projections. Input: float NCHW RGB [0, 1]."""
from __future__ import annotations

import torch
from torch import nn

LUMA = (0.299, 0.587, 0.114)
CHANNEL_WEIGHTS = {
    "red": (1., 0., 0.),
    "green": (0., 1., 0.),
    "blue": (0., 0., 1.),
}


def _check_image(rgb: torch.Tensor) -> None:
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"Expected [N, 3, H, W], got {tuple(rgb.shape)}")
    if not rgb.is_floating_point():
        raise TypeError("RGB must be floating-point tensor")


class FixedProjection(nn.Module):
    def __init__(self, weights=LUMA, dsac_normalize: bool = True):
        super().__init__()
        w = torch.as_tensor(weights, dtype=torch.float32)
        if w.shape != (3,) or not torch.isfinite(w).all() or (w < 0).any() or abs(float(w.sum()) - 1.) > 1e-6:
            raise ValueError("weights must be nonnegative and sum to 1")
        self.register_buffer("weights", w)
        self.dsac_normalize = dsac_normalize

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        _check_image(rgb)
        w = self.weights.to(device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
        gray = (rgb * w).sum(dim=1, keepdim=True)
        return (gray - 0.4) / 0.25 if self.dsac_normalize else gray


class LearnedLinearProjection(nn.Module):
    """Three scalar logits; positive weights summing to one via softmax."""

    def __init__(self, init_weights=LUMA, dsac_normalize: bool = True):
        super().__init__()
        init = torch.as_tensor(init_weights, dtype=torch.float32)
        if init.shape != (3,) or not torch.isfinite(init).all() or (init <= 0).any() or abs(float(init.sum()) - 1.) > 1e-6:
            raise ValueError("init_weights must be positive and sum to 1")
        self.logits = nn.Parameter(init.log())
        self.dsac_normalize = dsac_normalize

    @property
    def weights(self) -> torch.Tensor:
        return self.logits.softmax(dim=0)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        _check_image(rgb)
        w = self.weights.to(dtype=rgb.dtype).view(1, 3, 1, 1)
        gray = (rgb * w).sum(dim=1, keepdim=True)
        return (gray - 0.4) / 0.25 if self.dsac_normalize else gray
