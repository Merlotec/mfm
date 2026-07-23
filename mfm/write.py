"""
The write (design §7): context-parameterised kernel prediction.

The latent emits operator *coefficients* at coarse resolution, upsampled and
applied at full canvas resolution.  It never emits a field to be added:

    additive coarse field   u <- u + c,  c supported on |k| < k_c
                            -> cannot touch high k in principle
    multiplicative stencil  u <- g * u,  g compactly supported near 0
                            -> modes are smeared into neighbours, never truncated

A stencil with smooth coefficients is the discretisation of a
variable-coefficient PDE — advection by the large-scale velocity, straining by
the large-scale rate of strain (rapid distortion theory: precisely the
leading-order action of large scales on small ones).

Context enters as a hypernetwork: c_g generates a low-rank (LoRA-style) update
to the operator decoder's weights.  W_0 learns the operator family common to
all compressible flows; the low-rank term selects the member.  This is the
exact functional form — for a variable-coefficient PDE the discrete update
stencil IS a function of the equation coefficients.

Flux form on the conserved channels: predict face fluxes, take the divergence
— exactly conservative by telescoping, and it slots straight onto the MUSCL
right-hand side.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MFMConfig


class HyperLinear(nn.Module):
    """1x1-conv decoder layer whose weight is W_0 + A(c_g) B(c_g)^T (low rank).

    Full weight generation is unstable and enormous; rank-r adaptation over a
    shared base is the design's recommendation (§7.2).  With
    ctx_conditioning='concat' (ablation 9) the low-rank path is disabled and
    c_g is instead concatenated to the input by the caller.
    """

    def __init__(self, cfg: MFMConfig, in_ch: int, out_ch: int):
        super().__init__()
        r = cfg.hyper_rank
        self.use_hyper = cfg.ctx_conditioning == 'hyper'
        self.base = nn.Conv2d(in_ch, out_ch, 1)
        if self.use_hyper:
            self.to_A = nn.Linear(cfg.d_ctx_global, out_ch * r)
            self.to_B = nn.Linear(cfg.d_ctx_global, in_ch * r)
            nn.init.zeros_(self.to_A.weight)
            nn.init.zeros_(self.to_A.bias)
            self.r, self.in_ch, self.out_ch = r, in_ch, out_ch

    def forward(self, x: torch.Tensor, c_g: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.use_hyper:
            B = x.shape[0]
            A = self.to_A(c_g).view(B, self.out_ch, self.r)
            Bm = self.to_B(c_g).view(B, self.r, self.in_ch)
            # per-sample low-rank 1x1 conv: einsum over channels
            delta = torch.einsum('bor,bri,bihw->bohw', A, Bm, x)
            y = y + delta / self.r
        return y


class HyperDecode(nn.Module):
    """(h, c_g, c_s) -> stencil coefficients Theta at latent resolution.

    Emits per-face flux stencils for the flux-form write: for each of the two
    face orientations, k^2 taps per canvas channel.  c_s multiplies in as a
    spatial modulation for geometry (design §7.2: Theta = Decode(h; W(c_g)) o
    Mod(c_s)).
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.cfg = cfg
        k2 = cfg.kernel_size ** 2
        C = cfg.canvas_ch
        self.out_ch = 2 * C * k2 if cfg.write_mode == 'flux' else C * k2
        d = cfg.d_latent

        in_ch = d if cfg.ctx_conditioning == 'hyper' else d + cfg.d_ctx_global
        self.l1 = HyperLinear(cfg, in_ch, d)
        self.l2 = HyperLinear(cfg, d, self.out_ch)
        # start from the zero operator: the model begins as pure MUSCL
        nn.init.zeros_(self.l2.base.weight)
        assert self.l2.base.bias is not None
        nn.init.zeros_(self.l2.base.bias)

        s = cfg.canvas_size // cfg.latent_grid
        self.c_s_mod = nn.Conv2d(cfg.c_s_channels, d, kernel_size=s, stride=s)

    def forward(self, h: torch.Tensor, c_g: torch.Tensor,
                c_s: torch.Tensor) -> torch.Tensor:
        if self.cfg.ctx_conditioning == 'concat':               # ablation 9
            c_map = c_g.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, h.shape[-2], h.shape[-1])
            h = torch.cat([h, c_map], dim=1)
        x = F.gelu(self.l1(h, c_g))
        x = x * torch.sigmoid(self.c_s_mod(c_s))                # Mod(c_s)
        theta = self.l2(x, c_g)                                 # [B, out, G, G]
        # smooth coefficients at canvas resolution: bilinear upsample
        return F.interpolate(theta, size=(self.cfg.canvas_size,) * 2,
                             mode='bilinear', align_corners=False)


def _unfold_taps(u: torch.Tensor, k: int) -> torch.Tensor:
    """[B, C, H, W] -> [B, C, k^2, H, W]: the k x k neighbourhood of each cell."""
    B, C, H, W = u.shape
    cols = F.unfold(u, k, padding=k // 2)                       # [B, C k^2, H W]
    return cols.view(B, C, k * k, H, W)


class KernelWrite(nn.Module):
    """Apply the predicted spatially-varying stencil to the canvas at full res.

    flux mode      F_{i+1/2} = sum_j Theta_j o shift_j(u), then the divergence
                   — conservative by telescoping (column sums cancel), which is
                   the condition that matters; row-sum-zero (consistency) is
                   not imposed and learned diffusion remains expressible — the
                   spectral loss and the transfer-function diagnostic close
                   that gap.
    additive mode  (ablation 2) Theta collapses to a coarse correction field
                   added to u — the write the design argues against.
    """

    def __init__(self, cfg: MFMConfig):
        super().__init__()
        self.cfg = cfg
        self.k = cfg.kernel_size

    def forward(self, u: torch.Tensor, theta: torch.Tensor,
                mask_c: Optional[torch.Tensor] = None) -> torch.Tensor:
        """u: [B, C, Hc, Wc] canvas.  theta: HyperDecode output at canvas res.
        mask_c: [B or 1, 1, Hc, Wc] canvas-resolution fluid mask."""
        cfg = self.cfg
        B, C, H, W = u.shape
        k2 = self.k ** 2

        if cfg.write_mode == 'additive':
            corr = theta.view(B, C, k2, H, W).mean(dim=2)       # collapse taps
            if mask_c is not None:
                corr = corr * mask_c
            return u + corr

        taps = _unfold_taps(u, self.k)                          # [B, C, k^2, H, W]
        th = theta.view(B, 2, C, k2, H, W)
        Fx = (th[:, 0] * taps).sum(dim=2)                       # x-face flux
        Fy = (th[:, 1] * taps).sum(dim=2)                       # y-face flux

        if mask_c is not None:
            # zero flux through faces adjacent to obstacle cells (design §7.5)
            m = mask_c.float()
            open_x = m * torch.roll(m, shifts=-1, dims=-1)
            open_y = m * torch.roll(m, shifts=-1, dims=-2)
            Fx, Fy = Fx * open_x, Fy * open_y

        # divergence via telescoping differences: exactly conservative
        div = (Fx - torch.roll(Fx, shifts=1, dims=-1)) \
            + (Fy - torch.roll(Fy, shifts=1, dims=-2))
        if mask_c is not None:
            div = div * mask_c
        return u - div
