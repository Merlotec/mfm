"""
Context-conditioned GAN discriminator (design §10).

Conditioning on c_g is not optional: an unconditional discriminator enforces
the marginal statistics of the whole training distribution, which actively
fights the context mechanism — sharp features appropriate for one Reynolds
number are artefacts at another.  Conditioned on c, it is a membership
estimator for *this system's* manifold, and grad_q D(q|c) at inference is a
learned, context-aware projection (design §10, manifold handling).
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from .config import MFMConfig


class MFMDiscriminator(nn.Module):
    """
    Inputs
    ------
    frame  : [B, 4, H, W]   candidate next frame (prediction or ground truth)
    x_prev : [B, 4, H, W]   previous frame
    c_g    : [B, d_ctx_global]

    Output
    ------
    [B, 1] real/fake logit (BCEWithLogits).
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        d = cfg.disc_dim
        channels = [cfg.n_phys * 2, 64, 128, 256, 512]
        layers: list = []
        for i in range(len(channels) - 1):
            layers.append(spectral_norm(nn.Conv2d(
                channels[i], channels[i + 1], 4, stride=2, padding=1,
                bias=(i == 0))))
            if i > 0:
                layers.append(nn.InstanceNorm2d(channels[i + 1], affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv_proj = spectral_norm(nn.Linear(512, d))
        self.ctx_proj = spectral_norm(nn.Linear(cfg.d_ctx_global, d))
        self.head = nn.Sequential(
            spectral_norm(nn.Linear(d * 2, d * 2)), nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            spectral_norm(nn.Linear(d * 2, d)), nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(d, 1)),
        )
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, frame: torch.Tensor, x_prev: torch.Tensor,
                c_g: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_prev, frame], dim=1)
        conv_vec = self.conv_proj(self.pool(self.conv(x)).flatten(1))
        ctx_vec = self.ctx_proj(c_g)
        return self.head(torch.cat([conv_vec, ctx_vec], dim=-1))
