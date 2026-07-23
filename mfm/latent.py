"""
The latent stream h (design §5–§6): read, evolve, init.

h is (B, d_latent, 32, 32) — 1024 tokens, where the transformer lives and the
natural site for global attention.  It is the *memory*: the closure / history
of this trajectory, sufficient only for the correction it applies, never a
sufficient statistic for reconstruction.

Read  — nonlinear pooling of the canvas through the shared feature bank.
        The read queries u; it does not transform it.  u is unchanged, so a
        lossy read loses nothing — the compression sits on a side channel.
Evolve— gated ConvGRU (h is an RNN state over long rollouts; the usual reasons
        gating beats addition apply), with one global-attention mix per step
        and FiLM conditioning on c_g so context modulates the dynamics rather
        than occupying capacity.  Spectral norm < 1 on the recurrence keeps
        the h-dynamics contractive (echo state property) so burn-in works and
        drift stays bounded over 200+ steps.
Init  — h(0) from a short history window of this trajectory: spatially
        resolved, time-local — literally reading the memory kernel.  Distinct
        from c, which is spatially pooled and time-aggregated over the whole
        context *set* (per-system, not per-trajectory).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from .config import MFMConfig
from .features import build_features, N_FEATURES


class NonlinearPooledRead(nn.Module):
    """tau = pool(f(u)): coarse observation of fine-scale statistics (design §5).

    Operates at full resolution on q (the un-squeezed physical field) so the
    invariants are computed on the true grid, then strides down to the latent
    grid.  c_s is concatenated so pooled statistics are read in the knowledge
    of local geometry — near-wall behaviour is not mistaken for bulk
    turbulence.
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.cfg = cfg
        stride = cfg.img_size // cfg.latent_grid
        c_s_ch = cfg.c_s_channels
        self.pool = nn.Sequential(
            nn.Conv2d(N_FEATURES, cfg.d_latent, kernel_size=stride, stride=stride),
            nn.GroupNorm(8, cfg.d_latent), nn.GELU(),
        )
        # c_s lives at canvas resolution; bring it to the latent grid
        s = cfg.canvas_size // cfg.latent_grid
        self.c_s_pool = nn.Conv2d(c_s_ch, cfg.d_latent, kernel_size=s, stride=s)
        self.mix = nn.Conv2d(cfg.d_latent, cfg.d_latent, 3, padding=1)

    def forward(self, q: torch.Tensor, c_s: torch.Tensor, C_v, gamma,
                dx: float) -> torch.Tensor:
        f = build_features(q, C_v, gamma, dx, nonlinear=self.cfg.nonlinear_read)
        tau = self.pool(f) + self.c_s_pool(c_s)
        return self.mix(F.gelu(tau))                    # [B, d_latent, G, G]


class FiLM(nn.Module):
    """c_g -> per-channel (gamma, beta) modulation."""

    def __init__(self, d_ctx: int, channels: int):
        super().__init__()
        self.proj = nn.Linear(d_ctx, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c_g: torch.Tensor) -> torch.Tensor:
        g, b = self.proj(c_g).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return x * (1.0 + g) + b


class LatentAttention(nn.Module):
    """One global self-attention mix over the 1024 latent tokens."""

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        d = cfg.d_latent
        self.attn = nn.MultiheadAttention(d, cfg.n_latent_heads, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.norm2 = nn.LayerNorm(d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.n_latent_tokens, d))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, C, G, _ = h.shape
        x = h.flatten(2).transpose(1, 2) + self.pos
        n = self.norm(x)
        x = x + self.attn(n, n, n, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x.transpose(1, 2).view(B, C, G, G)


class GatedLatentEvolve(nn.Module):
    """ConvGRU update h <- (1-z) h + z h~, FiLM-conditioned on c_g (design §6).

    The candidate/gate convolutions carry spectral norm so the recurrence is
    contractive; a weak ||h||^2 penalty in the loss handles the magnitude,
    since nothing else in the loss touches h directly.
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        d = cfg.d_latent
        self.gates = spectral_norm(nn.Conv2d(2 * d, 2 * d, 3, padding=1))
        self.cand = spectral_norm(nn.Conv2d(2 * d, d, 3, padding=1))
        self.film_g = FiLM(cfg.d_ctx_global, 2 * d)
        self.film_c = FiLM(cfg.d_ctx_global, d)
        self.attn = LatentAttention(cfg)

    def forward(self, h: torch.Tensor, tau: torch.Tensor,
                c_g: torch.Tensor) -> torch.Tensor:
        zr = torch.sigmoid(self.film_g(self.gates(torch.cat([h, tau], dim=1)), c_g))
        z, r = zr.chunk(2, dim=1)
        h_tilde = torch.tanh(self.film_c(self.cand(torch.cat([r * h, tau], dim=1)), c_g))
        h = (1.0 - z) * h + z * h_tilde
        return self.attn(h)


class InitLatent(nn.Module):
    """h(0) from the last k observed frames of THIS trajectory (design §6).

    Seeds with derived physical quantities via the shared feature bank — for
    compressible NS, unresolved stress is exactly what the closure term should
    contain.
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.cfg = cfg
        stride = cfg.img_size // cfg.latent_grid
        d = cfg.d_latent
        self.enc = nn.Sequential(
            nn.Conv2d(N_FEATURES * cfg.h_history, d, kernel_size=stride, stride=stride),
            nn.GroupNorm(8, d), nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
        )
        self.film = FiLM(cfg.d_ctx_global, d)

    def forward(self, history: torch.Tensor, c_g: torch.Tensor, C_v, gamma,
                dx: float) -> torch.Tensor:
        """history: [B, k, 4, H, W] — the k frames ending at t=0."""
        k = history.shape[1]
        feats = torch.cat(
            [build_features(history[:, t], C_v, gamma, dx,
                            nonlinear=self.cfg.nonlinear_read) for t in range(k)],
            dim=1)
        return torch.tanh(self.film(self.enc(feats), c_g))
