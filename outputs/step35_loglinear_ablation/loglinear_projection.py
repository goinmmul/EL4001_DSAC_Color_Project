"""Single-image DSAC* adaptation of weighted log RGB responses.

The fixed training-split calibration differs from Clement et al.'s pairwise rescaling.
"""
import math
import torch
from torch import nn

LUMA = (0.299, 0.587, 0.114)
EPSILON = 1 / 255


class LogLinearProjection(nn.Module):
    def __init__(self, mu_d, sigma_d, mu_e, sigma_e):
        super().__init__()
        values = (mu_d, sigma_d, mu_e, sigma_e)
        if not all(math.isfinite(float(x)) for x in values) or sigma_d <= 0 or sigma_e <= 0:
            raise ValueError('calibration statistics must be finite with positive standard deviations')
        self.logits = nn.Parameter(torch.tensor(LUMA, dtype=torch.float32).log())
        for name, value in zip(('mu_d', 'sigma_d', 'mu_e', 'sigma_e'), values):
            self.register_buffer(name, torch.tensor(float(value), dtype=torch.float32))

    @property
    def weights(self):
        return self.logits.softmax(dim=0)

    def components(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
            raise ValueError('expected float RGB [N,3,H,W]')
        f = (self.weights.to(rgb.dtype).view(1,3,1,1) * torch.log(rgb + EPSILON)).sum(dim=1, keepdim=True)
        adjusted = self.mu_d + (f - self.mu_e) * (self.sigma_d / self.sigma_e)
        gray = adjusted.clamp(0, 1)
        return f, adjusted, gray

    def forward(self, rgb):
        _, _, gray = self.components(rgb)
        return (gray - 0.4) / 0.25
