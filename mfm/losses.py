"""
Losses (design §10).

MSE alone is insufficient: blur is MSE-optimal, so without a per-wavenumber
term the fine path gets no gradient and collapses.  The band-weighted spectral
loss is load-bearing — it separates information-theoretic preservation
(recoverable in principle) from representational preservation (the visible
field is actually sharp).

KL term: weight low.  Too high collapses q(c|C) to the prior, which is exactly
the context-ignored failure mode.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.fft


class FluidLoss(nn.Module):
    """MSE + L1 over valid (fluid) pixels only, matching hfm/dfm conventions."""

    def __init__(self, l1_weight: float = 0.05,
                 pixel_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.l1_weight = l1_weight
        if pixel_mask is not None:
            self.register_buffer('pixel_mask', pixel_mask)
        else:
            self.pixel_mask = None

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.pixel_mask is None:
            d = pred - target
        else:
            m = self.pixel_mask.expand_as(pred).bool()
            d = pred[m] - target[m]
        return d.pow(2).mean() + self.l1_weight * d.abs().mean()


def radial_bin_index(H: int, W: int, device) -> torch.Tensor:
    """|k| shell index for each rfft2 mode -> [H, W//2+1] long tensor."""
    ky = torch.fft.fftfreq(H, device=device) * H
    kx = torch.fft.rfftfreq(W, device=device) * W
    K = (ky[:, None] ** 2 + kx[None, :] ** 2).sqrt()
    return K.round().long().clamp_max(min(H, W) // 2)


class SpectralLoss(nn.Module):
    """Band-weighted per-shell energy matching (design §10).

    Compares log per-shell energy of prediction and target, weighting high
    wavenumbers up by `high_k_weight` (linearly ramped over shells).  Working
    in log-energy makes the high-k tail — orders of magnitude below the mean
    flow — carry gradient instead of vanishing under an absolute metric.
    """

    def __init__(self, high_k_weight: float = 2.0,
                 pixel_mask: Optional[torch.Tensor] = None):
        super().__init__()
        self.high_k_weight = high_k_weight
        if pixel_mask is not None:
            self.register_buffer('pixel_mask', pixel_mask)
        else:
            self.pixel_mask = None
        self._bins: Optional[torch.Tensor] = None

    def _shell_energy(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, H, W] -> [B, C, n_shells] radially binned power."""
        H, W = x.shape[-2:]
        if self._bins is None or self._bins.shape != (H, W // 2 + 1) \
                or self._bins.device != x.device:
            self._bins = radial_bin_index(H, W, x.device)
        power = torch.fft.rfft2(x, norm='ortho').abs().pow(2)  # [B, C, H, W/2+1]
        n_shells = int(self._bins.max().item()) + 1
        flatp = power.flatten(0, 1).flatten(1)                  # [BC, HW']
        idx = self._bins.flatten()
        shells = torch.zeros(flatp.shape[0], n_shells, device=x.device,
                             dtype=flatp.dtype)
        shells.scatter_add_(1, idx.expand_as(flatp), flatp)
        return shells.view(*x.shape[:2], n_shells)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.pixel_mask is not None:
            m = self.pixel_mask.to(pred.dtype)
            pred, target = pred * m, target * m
        e_pred = self._shell_energy(pred).clamp_min(1e-12).log()
        e_tgt = self._shell_energy(target).clamp_min(1e-12).log()
        n_shells = e_pred.shape[-1]
        w = torch.linspace(1.0, self.high_k_weight, n_shells, device=pred.device)
        return ((e_pred - e_tgt).pow(2) * w).mean()


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL( N(mu, sigma^2) || N(0, I) ), mean over batch."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1).mean()


def latent_norm_penalty(h: Optional[torch.Tensor]) -> torch.Tensor:
    """Weak ||h||^2 — nothing else in the loss touches h, so its magnitude
    would otherwise wander over long rollouts."""
    if h is None:
        return torch.tensor(0.0)
    return h.pow(2).mean()
