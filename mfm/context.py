"""
The context encoder (design §3): infers the operator from observed evolution.

Input is a set of N observed transitions from the same system as the query
(same PDE parameters and BCs, independently sampled ICs).  Output is two
objects, because global and spatial context are different things:

    c_g : [B, d_ctx_global]            pooled vector — dynamics parameters
    c_s : [B, c_s_channels, Hc, Wc]    per-location field — geometry, BC type

Scalar parameters (viscosity, gamma, forcing amplitude) are global and a
pooled vector represents them fine.  Boundary conditions are NOT global:
"no-slip on the left wall, cylinder at (0.3, 0.5)" is irreducibly spatial, and
a model conditioned only on c_g will hallucinate boundary behaviour in the
wrong places.  Where an explicit geometry mask is available it is fed directly
— inference is reserved for the parameters that genuinely are not given.

Aggregation is permutation-invariant and variable-length: learned query tokens
cross-attend to all context tokens (Perceiver/ISAB), O(N*M) not quadratic.

Bayesian head: emits q(c | C) = N(mu, diag sigma^2).  sigma shrinks as N grows
(directly plottable), under-determined systems give honest uncertainty, and
sampling c yields a rollout ensemble whose spread reflects operator ambiguity.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from .config import MFMConfig
from .features import transition_features, N_TRANSITION_FEATURES


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, int(dim * mult)), nn.GELU(),
            nn.Linear(int(dim * mult), dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention + FFN: queries attend to a token set."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim)
        self.norm_ffn = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        n_kv = self.norm_kv(kv)
        q = q + self.attn(self.norm_q(q), n_kv, n_kv, need_weights=False)[0]
        return q + self.ffn(self.norm_ffn(q))


class ContextEncoder(nn.Module):
    """
    Forward inputs
    --------------
    context : list of N trajectories, each [B, L, 4, H, W] (physical units)
    dt, dx  : scalars — passed explicitly, otherwise the model cannot separate
              "high viscosity" from "large timestep" (design §3.3)
    mask    : [B or 1, 1, H, W] geometry mask (1 = fluid), optional

    Returns
    -------
    c_g       : [B, d_ctx_global]   (a sample when bayesian, mu at eval)
    c_s       : [B, c_s_channels, Hc, Wc]
    mu, logvar: posterior parameters (None when not bayesian) for the KL term
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_ctx_tok
        Hc = cfg.canvas_size

        # transition features -> latent-grid tokens (stride to 32x32)
        stride = cfg.img_size // cfg.latent_grid
        self.tokenizer = nn.Sequential(
            nn.Conv2d(N_TRANSITION_FEATURES + 1, d, kernel_size=stride,
                      stride=stride),                      # +1: geometry mask
            nn.GroupNorm(8, d), nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
        )
        # dt / dx enter as globally-broadcast scalar embeddings
        self.scalar_embed = nn.Linear(2, d)

        self.pos = nn.Parameter(torch.zeros(1, cfg.latent_grid ** 2, d))
        nn.init.trunc_normal_(self.pos, std=0.02)

        # Perceiver aggregation over all (trajectory, space) tokens
        self.queries = nn.Parameter(torch.zeros(1, cfg.n_ctx_queries, d))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.agg = nn.ModuleList([CrossAttnBlock(d, cfg.n_ctx_heads)
                                  for _ in range(2)])
        self.self_mix = nn.MultiheadAttention(d, cfg.n_ctx_heads, batch_first=True)
        self.self_norm = nn.LayerNorm(d)

        # global head: mu (+ logvar when bayesian)
        out_dim = cfg.d_ctx_global * (2 if cfg.bayesian_context else 1)
        self.global_head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, cfg.d_ctx_global), nn.GELU(),
            nn.Linear(cfg.d_ctx_global, out_dim),
        )

        # spatial head: mask + per-location mean transition statistics -> c_s
        # (canvas resolution).  The residual statistics capture boundary
        # behaviour observable in the evolution for cases where the mask is
        # incomplete (design §3.2).
        s_stride = cfg.img_size // Hc
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(1 + N_TRANSITION_FEATURES, 64, kernel_size=s_stride,
                      stride=s_stride),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, cfg.c_s_channels, 3, padding=1),
        )

    # -- helpers ----------------------------------------------------------

    def _tokenize(self, traj: torch.Tensor, C_v, gamma, dt: float, dx: float,
                  mask: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """One trajectory [B, L, 4, H, W] -> (tokens [B, L-1, G^2, d], mean feats)."""
        B, L = traj.shape[:2]
        toks, feats_sum = [], None
        for t in range(L - 1):
            f = transition_features(traj[:, t], traj[:, t + 1], C_v, gamma, dt,
                                    dx, nonlinear=self.cfg.nonlinear_read)
            feats_sum = f if feats_sum is None else feats_sum + f
            m = (mask if mask is not None
                 else f.new_ones(B, 1, *f.shape[-2:])).expand(B, 1, *f.shape[-2:])
            tok = self.tokenizer(torch.cat([f, m], dim=1))      # [B, d, G, G]
            toks.append(tok.flatten(2).transpose(1, 2) + self.pos)
        assert feats_sum is not None
        return torch.stack(toks, dim=1), feats_sum / (L - 1)

    # -- forward ----------------------------------------------------------

    def forward(self, context: List[torch.Tensor], C_v, gamma,
                dt: float, dx: float,
                mask: Optional[torch.Tensor] = None,
                sample: bool = True):
        cfg = self.cfg
        B = context[0].shape[0]

        all_tokens, feat_means = [], []
        for traj in context:
            toks, fmean = self._tokenize(traj, C_v, gamma, dt, dx, mask)
            all_tokens.append(toks.flatten(1, 2))     # [B, (L-1) G^2, d]
            feat_means.append(fmean)
        tokens = torch.cat(all_tokens, dim=1)          # [B, N (L-1) G^2, d]

        scalars = tokens.new_tensor([math.log(dt), math.log(dx)]).expand(B, 2)
        tokens = tokens + self.scalar_embed(scalars).unsqueeze(1)

        q = self.queries.expand(B, -1, -1)
        for blk in self.agg:
            q = blk(q, tokens)
        n = self.self_norm(q)
        q = q + self.self_mix(n, n, n, need_weights=False)[0]

        pooled = q.mean(dim=1)                         # [B, d]
        head = self.global_head(pooled)

        mu = logvar = None
        if cfg.bayesian_context:
            mu, logvar = head.chunk(2, dim=-1)
            logvar = logvar.clamp(-10.0, 5.0)
            if sample and self.training:
                c_g = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            else:
                c_g = mu
        else:
            c_g = head

        # spatial context from the mask + time-mean transition statistics
        fmean = torch.stack(feat_means).mean(0)
        m = (mask if mask is not None
             else fmean.new_ones(B, 1, *fmean.shape[-2:])).expand(B, 1, *fmean.shape[-2:])
        c_s = self.spatial_enc(torch.cat([m, fmean], dim=1))

        if not cfg.use_c_s:                            # ablation 10
            c_s = torch.zeros_like(c_s)
        return c_g, c_s, mu, logvar


class GivenContext(nn.Module):
    """Ablation 8: c_g from ground-truth parameters instead of inference.

    Feeding the true parameters through the same hypernetwork path validates
    that operator-parameterisation works, decoupled from whether inference
    works — build order step 3 before step 4.
    """

    def __init__(self, cfg: MFMConfig, n_params: int):
        super().__init__()
        self.cfg = cfg
        self.mlp = nn.Sequential(
            nn.Linear(n_params, 128), nn.GELU(),
            nn.Linear(128, cfg.d_ctx_global),
        )
        s_stride = cfg.img_size // cfg.canvas_size
        self.spatial = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=s_stride, stride=s_stride), nn.GELU(),
            nn.Conv2d(32, cfg.c_s_channels, 3, padding=1),
        )

    def forward(self, params: torch.Tensor, mask: Optional[torch.Tensor],
                img_size: int):
        B = params.shape[0]
        c_g = self.mlp(params)
        m = (mask if mask is not None
             else params.new_ones(1, 1, img_size, img_size)).expand(B, 1, img_size, img_size)
        c_s = self.spatial(m.float())
        if not self.cfg.use_c_s:
            c_s = torch.zeros_like(c_s)
        return c_g, c_s, None, None
