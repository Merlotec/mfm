"""
Configuration for MFM — the in-context dual-stream canvas/latent surrogate.

Three streams, factorised by what each is invariant to:

    u  canvas   varies over space and time   — the state    (never compressed)
    h  latent   varies over time             — the memory   (closure / history)
    c  context  fixed per episode            — the operator (which PDE / BCs)

Every ablation in the design table is a flag here rather than a separate model,
so `scripts/train.py --ablation N` selects a variant without touching the code.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class MFMConfig:
    # ---- resolution -------------------------------------------------------
    img_size:    int = 256      # physical grid (rendered from the FVM mesh)
    n_phys:      int = 4        # conserved variables (rho*vx, rho*vy, rho, E)
    squeeze:     int = 2        # invertible 2x2 downsample -> canvas 128
    canvas_aux:  int = 0        # auxiliary canvas channels (keep <= 16)

    # ---- latent -----------------------------------------------------------
    d_latent:      int = 256    # channels of h
    latent_grid:   int = 32     # h is (B, d_latent, 32, 32) -> 1024 tokens
    n_latent_heads: int = 8
    h_history:     int = 4      # frames of history read by InitLatent

    # ---- context ----------------------------------------------------------
    d_ctx_tok:     int = 256    # per-location context token width
    d_ctx_global:  int = 512    # dim(c_g)
    c_s_channels:  int = 32     # channels of the spatial context field c_s
    n_ctx_queries: int = 32     # learned queries in the Perceiver aggregator
    n_ctx_heads:   int = 8
    ctx_len:       int = 5      # L: frames per context trajectory
    n_ctx_max:     int = 4      # N_max: context trajectories per episode
    bayesian_context: bool = True   # emit q(c|C) = N(mu, diag sigma^2)

    # ---- block structure --------------------------------------------------
    # Rate decoupling: cost is (canvas touches) x (full-res work), so run several
    # latent-only steps per canvas write.
    n_latent_steps: int = 8
    write_after:   Tuple[int, ...] = (2, 5, 8)
    kernel_size:   int = 3      # k of the predicted k x k stencil (3 or 5)
    hyper_rank:    int = 16     # LoRA rank of the context hypernetwork

    # ---- classical baseline ----------------------------------------------
    use_muscl:          bool = True
    muscl_max_substeps: int = 4       # CFL-limited substeps per frame interval
    muscl_cfl:          float = 0.4

    # ---- hard constraints (applied after every canvas write) --------------
    rho_min: float = 1e-3
    T_min:   float = 1e-2

    # ---- ablation switches (see the design's ablation table) --------------
    # 'inferred' -> c from the context encoder      (the full model)
    # 'given'    -> c from ground-truth parameters  (ablation 8, inference gap)
    # 'none'     -> c = 0                           (ablation 7)
    context_mode:  str  = 'inferred'
    # 'hyper'  -> c generates the operator weights  (the design)
    # 'concat' -> c is concatenated to the decoder input (ablation 9)
    ctx_conditioning: str = 'hyper'
    use_c_s:       bool = True    # ablation 10: c_g only, no spatial context
    use_latent:    bool = True    # ablation 5: dim(h) = 0
    nonlinear_read: bool = True   # ablation 3: linear pooled read
    # 'flux'     -> conservative face-flux stencil  (the design)
    # 'additive' -> upsample-and-add coarse field   (ablation 2)
    write_mode:    str  = 'flux'

    # ---- training ---------------------------------------------------------
    rollout_horizon: int = 4      # unrolled steps with gradient
    noise_std:       float = 0.0  # on-policy input noise (stage 4)

    # loss weights
    l1_weight:       float = 0.05
    spectral_weight: float = 0.5   # load-bearing: without it the fine path blurs
    spectral_high_k: float = 2.0   # extra weight on the top half of the spectrum
    kl_weight:       float = 1e-4  # keep low or c collapses to the prior
    h_reg_weight:    float = 1e-5

    # GAN
    disc_dim:        int = 128
    disc_adv_weight: float = 0.01
    disc_lr:         float = 1e-4

    # memory
    gradient_checkpointing: bool = False

    # ---- derived ----------------------------------------------------------
    @property
    def canvas_size(self) -> int:
        return self.img_size // self.squeeze

    @property
    def canvas_ch(self) -> int:
        """Physical canvas channels after the squeeze, plus any auxiliaries."""
        return self.n_phys * self.squeeze ** 2 + self.canvas_aux

    @property
    def n_latent_tokens(self) -> int:
        return self.latent_grid ** 2

    def validate(self) -> None:
        if self.canvas_aux > 16:
            raise ValueError('canvas_aux > 16: canvas cost scales with full-res '
                             'cells x channels — keep the canvas narrow.')
        if self.img_size % (self.squeeze * self.latent_grid) != 0:
            raise ValueError('img_size must be divisible by squeeze * latent_grid')
        if self.context_mode not in ('inferred', 'given', 'none'):
            raise ValueError(f'bad context_mode {self.context_mode!r}')
        if self.ctx_conditioning not in ('hyper', 'concat'):
            raise ValueError(f'bad ctx_conditioning {self.ctx_conditioning!r}')
        if self.write_mode not in ('flux', 'additive'):
            raise ValueError(f'bad write_mode {self.write_mode!r}')
        if self.kernel_size % 2 == 0:
            raise ValueError('kernel_size must be odd')
        if max(self.write_after) > self.n_latent_steps:
            raise ValueError('write_after indexes past n_latent_steps')


# ---------------------------------------------------------------------------
# Ablation presets
# ---------------------------------------------------------------------------
# Keys match the design's ablation table; values are overrides on the base cfg.
ABLATIONS: dict[int, dict] = {
    0:  {'_name': 'MUSCL only',              'use_latent': False, 'context_mode': 'none',
         'write_mode': 'flux', '_muscl_only': True},
    2:  {'_name': 'additive coarse write',   'write_mode': 'additive'},
    3:  {'_name': 'linear pooled read',      'nonlinear_read': False},
    4:  {'_name': 'no spectral loss',        'spectral_weight': 0.0},
    5:  {'_name': 'dim(h) = 0',              'use_latent': False},
    6:  {'_name': '1-step training only',    'rollout_horizon': 1},
    7:  {'_name': 'no context (c = 0)',      'context_mode': 'none'},
    8:  {'_name': 'context given',           'context_mode': 'given'},
    9:  {'_name': 'context concatenated',    'ctx_conditioning': 'concat'},
    10: {'_name': 'c_g only, no c_s',        'use_c_s': False},
    12: {'_name': 'full model',              },
}


def apply_ablation(cfg: MFMConfig, n: int) -> MFMConfig:
    """Return a copy of cfg with ablation `n`'s overrides applied."""
    from copy import deepcopy
    if n not in ABLATIONS:
        raise ValueError(f'unknown ablation {n}; known: {sorted(ABLATIONS)}')
    cfg = deepcopy(cfg)
    for k, v in ABLATIONS[n].items():
        if k.startswith('_'):
            continue
        setattr(cfg, k, v)
    cfg.validate()
    return cfg
