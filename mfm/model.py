"""
MFM: the assembled dual-stream canvas/latent surrogate (design §4).

Per rollout step (one frame interval dt):

    q_muscl = MUSCL(q ; c_g-decoded params)          classical baseline
    u       = squeeze(q_muscl)                       canvas, lossless
    for s in 1..n_latent_steps:
        tau = NonlinearPooledRead(q_current, c_s)    coarse view of fine stats
        h   = GatedLatentEvolve(h, tau, c_g)         global attention, ConvGRU
        if s in write_after:
            Theta = HyperDecode(h, c_g, c_s)
            u     = KernelWrite(u, Theta, m)         stencil at full res
    q       = unsqueeze(u)
    q       = enforce_constraints(q); wall BCs from m

The canvas persists across blocks and across rollout steps — no encode/decode
round trip anywhere.  The canvas path gets NO global coupling (local operators
only) so long-range information must route through h, and neither canvas nor
latent sees the raw PDE parameters — everything about the system's identity
arrives through c (design §9: forcing the division of labour).

c also decodes to the physical parameters the MUSCL step needs (gamma, C_v,
viscosity): the classical baseline is context-aware and the network corrects
the residual.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MFMConfig
from .context import ContextEncoder, GivenContext
from .latent import NonlinearPooledRead, GatedLatentEvolve, InitLatent
from .write import HyperDecode, KernelWrite
from .physics import squeeze2d, unsqueeze2d, enforce_constraints
from .muscl import muscl_step, apply_wall_bc

# ground-truth parameter vector layout for context_mode='given' and the linear
# probe: log-scaled where the sweep samples log-uniformly.
PARAM_KEYS = ['viscosity', 'visc_bulk', 'thermal_cond', 'C_v', 'gamma',
              'rho_inf', 'T_inf', 'v_n_inf']
LOG_PARAMS = {'viscosity', 'visc_bulk', 'thermal_cond'}


def params_to_vector(params: dict, device) -> torch.Tensor:
    """params.json dict -> [n_params] float tensor (log where log-sampled)."""
    import math
    vals = []
    for k in PARAM_KEYS:
        v = float(params.get(k, 0.0))
        vals.append(math.log(max(v, 1e-12)) if k in LOG_PARAMS else v)
    return torch.tensor(vals, dtype=torch.float32, device=device)


class PhysParamHead(nn.Module):
    """c_g -> (gamma, C_v, viscosity) for the context-aware MUSCL baseline.

    Softplus-bounded to physical ranges so a bad c cannot hand the classical
    solver an unphysical gamma.
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_ctx_global, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, c_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_raw, cv_raw, mu_raw = self.mlp(c_g).unbind(-1)
        gamma = 1.05 + F.softplus(g_raw)          # > 1.05
        C_v = 0.5 + F.softplus(cv_raw + 1.0)      # > 0.5
        visc = F.softplus(mu_raw - 4.0)           # small, >= 0
        return gamma, C_v, visc


class MFM(nn.Module):
    """In-context dual-stream canvas/latent surrogate for compressible CFD."""

    def __init__(self, cfg: MFMConfig, n_given_params: int = len(PARAM_KEYS)):
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        if cfg.context_mode == 'inferred':
            self.context_encoder: Optional[nn.Module] = ContextEncoder(cfg)
        elif cfg.context_mode == 'given':
            self.context_encoder = GivenContext(cfg, n_given_params)
        else:
            self.context_encoder = None

        self.phys_head = PhysParamHead(cfg)
        if cfg.use_latent:
            self.read = NonlinearPooledRead(cfg)
            self.evolve = GatedLatentEvolve(cfg)
            self.init_latent = InitLatent(cfg)
        self.decode = HyperDecode(cfg)
        self.write = KernelWrite(cfg)

    # -- context -----------------------------------------------------------

    def encode_context(self, context: List[torch.Tensor], dt: float, dx: float,
                       mask: Optional[torch.Tensor] = None,
                       given_params: Optional[torch.Tensor] = None,
                       sample: bool = True):
        """Computed ONCE per episode and frozen (design §4).

        Returns (c_g, c_s, mu, logvar).  For 'none' mode both are zeros — the
        model then has no access to the system's identity, which is the point
        of ablation 7.
        """
        cfg = self.cfg
        if cfg.context_mode == 'inferred':
            assert context, 'inferred context needs at least one trajectory'
            # bootstrap physical params for the feature bank from priors; the
            # bank only uses them inside smooth invariants, so rough is fine.
            C_v0, gamma0 = 2.0, 1.4
            enc = self.context_encoder
            assert isinstance(enc, ContextEncoder)
            return enc(context, C_v0, gamma0, dt, dx, mask=mask, sample=sample)
        if cfg.context_mode == 'given':
            assert given_params is not None
            enc = self.context_encoder
            assert isinstance(enc, GivenContext)
            return enc(given_params, mask, cfg.img_size)

        # context_mode == 'none': zero operator selection
        B = (context[0].shape[0] if context
             else (given_params.shape[0] if given_params is not None else 1))
        dev = (context[0].device if context
               else (given_params.device if given_params is not None
                     else next(self.parameters()).device))
        c_g = torch.zeros(B, cfg.d_ctx_global, device=dev)
        c_s = torch.zeros(B, cfg.c_s_channels, cfg.canvas_size, cfg.canvas_size,
                          device=dev)
        return c_g, c_s, None, None

    # -- latent init -------------------------------------------------------

    def init_hidden(self, history: torch.Tensor, c_g: torch.Tensor,
                    dx: float) -> Optional[torch.Tensor]:
        """h(0) from the last h_history frames of the query trajectory."""
        if not self.cfg.use_latent:
            return None
        gamma, C_v, _ = self.phys_head(c_g)
        return self.init_latent(history, c_g, C_v, gamma, dx)

    # -- one rollout step --------------------------------------------------

    def step(self, q: torch.Tensor, h: Optional[torch.Tensor],
             c_g: torch.Tensor, c_s: torch.Tensor, dt: float, dx: float,
             mask: Optional[torch.Tensor] = None,
             collect_theta: bool = False):
        """Advance one frame interval.  Returns (q_next, h_next, thetas).

        thetas (list of stencil maps) is returned only when collect_theta —
        used by the transfer-function diagnostic (design §11).
        """
        cfg = self.cfg
        gamma, C_v, visc = self.phys_head(c_g)

        # classical context-aware baseline
        if cfg.use_muscl:
            q_base = muscl_step(q, dt, C_v, gamma, visc, dx, mask,
                                cfl=cfg.muscl_cfl,
                                max_substeps=cfg.muscl_max_substeps)
        else:
            q_base = q

        mask_c = None
        if mask is not None:
            # canvas-resolution mask: a canvas cell is fluid iff all its pixels are
            mask_c = (F.avg_pool2d(mask.float(), cfg.squeeze) > 0.999).float()

        u = squeeze2d(q_base, cfg.squeeze)
        thetas: List[torch.Tensor] = []

        if cfg.use_latent and h is not None:
            for s in range(1, cfg.n_latent_steps + 1):
                q_now = unsqueeze2d(u, cfg.squeeze)
                tau = self.read(q_now, c_s, C_v, gamma, dx)
                h = self.evolve(h, tau, c_g)
                if s in cfg.write_after:
                    theta = self.decode(h, c_g, c_s)
                    if collect_theta:
                        thetas.append(theta)
                    u = self.write(u, theta, mask_c)
        else:                                          # ablation 5: no memory
            tau0 = None
            for s in cfg.write_after:
                q_now = unsqueeze2d(u, cfg.squeeze)
                # decode straight from a pooled read; keeps the write path alive
                if tau0 is None and hasattr(self, 'read'):
                    tau0 = self.read(q_now, c_s, C_v, gamma, dx)
                theta = self.decode(
                    tau0 if tau0 is not None
                    else torch.zeros(q.shape[0], cfg.d_latent, cfg.latent_grid,
                                     cfg.latent_grid, device=q.device),
                    c_g, c_s)
                if collect_theta:
                    thetas.append(theta)
                u = self.write(u, theta, mask_c)

        q_next = unsqueeze2d(u, cfg.squeeze)
        q_next = enforce_constraints(q_next, C_v, cfg.rho_min, cfg.T_min)
        q_next = apply_wall_bc(q_next, mask, C_v)
        return q_next, h, thetas

    # -- rollout -----------------------------------------------------------

    def rollout(self, q0: torch.Tensor, history: torch.Tensor,
                context: List[torch.Tensor], n_steps: int, dt: float, dx: float,
                mask: Optional[torch.Tensor] = None,
                given_params: Optional[torch.Tensor] = None,
                sample_context: bool = False) -> torch.Tensor:
        """Full inference rollout.  Returns [B, n_steps, 4, H, W]."""
        c_g, c_s, _, _ = self.encode_context(context, dt, dx, mask=mask,
                                             given_params=given_params,
                                             sample=sample_context)
        h = self.init_hidden(history, c_g, dx)
        q, out = q0, []
        for _ in range(n_steps):
            q, h, _ = self.step(q, h, c_g, c_s, dt, dx, mask)
            out.append(q)
        return torch.stack(out, dim=1)
