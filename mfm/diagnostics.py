"""
Diagnostics (design §11) — build these EARLY; they separate "mechanism broken"
from "parameter not identifiable" long before rollout metrics can.

  linear_probe          R^2 of a linear map c_g -> ground-truth parameters.
                        The single most informative plot in the project.
  posterior_width       sigma(c) vs context size N: should fall monotonically;
                        flat means the context path is dead.
  stencil_transfer      FFT of the learned stencil -> |1 + Theta_hat(k)| per
                        write.  < 1 in the high-k band = that write attenuates.
  energy_spectrum       E(k) of a field; plot at steps 1/10/50/200 vs truth —
                        high-k tail decay is the canonical failure signature.
  context_swap          swap c between two episodes, confirm the rollout moves
                        in the physically correct direction.  A model unmoved
                        by a swapped context is not doing in-context learning.
"""

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .config import MFMConfig
from .model import PARAM_KEYS


# ---------------------------------------------------------------------------
# Linear probe on c_g
# ---------------------------------------------------------------------------

@torch.no_grad()
def linear_probe(c_gs: torch.Tensor, params: torch.Tensor,
                 keys: Sequence[str] = tuple(PARAM_KEYS)) -> Dict[str, float]:
    """Fit ridge regression c_g -> each parameter; report R^2 per parameter.

    c_gs   : [n, d_ctx_global] collected over episodes (model frozen)
    params : [n, n_params] ground-truth vectors (log-scaled where log-sampled)

    Near-zero R^2 on e.g. viscosity means either the context window is too
    short for dissipation to be visible or the parameter is genuinely not
    identifiable — the model's failure is then correct behaviour, not a bug
    (design §3.6).
    """
    X = c_gs.double()
    X = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], dim=1)
    lam = 1e-3 * len(X)
    A = X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype)
    W = torch.linalg.solve(A, X.T @ params.double())
    pred = X @ W
    out = {}
    for j, k in enumerate(keys[:params.shape[1]]):
        y, yhat = params[:, j].double(), pred[:, j]
        ss_res = ((y - yhat) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum().clamp_min(1e-12)
        out[k] = float(1.0 - ss_res / ss_tot)
    return out


@torch.no_grad()
def posterior_width_vs_n(model, batches: List[dict], device,
                         dx: float = 1.0) -> Dict[int, float]:
    """Mean posterior sigma of q(c|C) as a function of context size N."""
    widths: Dict[int, List[float]] = {}
    for batch in batches:
        context = batch['context'].to(device)
        mask = batch['mask'].to(device)
        dt = float(batch['dt'])
        n_max = context.shape[1]
        for n in range(1, n_max + 1):
            ctx_list = [context[:, i] for i in range(n)]
            _, _, _mu, logvar = model.encode_context(ctx_list, dt, dx, mask=mask,
                                                     sample=False)
            if logvar is None:
                return {}
            widths.setdefault(n, []).append(
                float((0.5 * logvar).exp().mean().item()))
    return {n: float(np.mean(v)) for n, v in sorted(widths.items())}


# ---------------------------------------------------------------------------
# Stencil transfer function
# ---------------------------------------------------------------------------

@torch.no_grad()
def stencil_transfer(theta: torch.Tensor, cfg: MFMConfig,
                     point: Optional[tuple[int, int]] = None,
                     n_freq: int = 64) -> np.ndarray:
    """|1 + Theta_hat(k)| along k_x for one write's stencil at one point.

    theta: one HyperDecode output [B, ..., Hc, Wc].  Uses the first batch
    element, x-face fluxes, averaged over canvas channels.  Values below 1 at
    high k mean the write attenuates fine structure — visible here long before
    it appears as blur at rollout step 200.
    """
    k = cfg.kernel_size
    C = cfg.canvas_ch
    B, _, H, W = theta.shape
    y, x = point if point is not None else (H // 2, W // 2)
    th = theta.view(B, -1, C, k * k, H, W)[0, 0, :, :, y, x]   # [C, k^2]
    taps = th.view(C, k, k).mean(0).cpu().numpy()               # mean stencil

    ks = np.linspace(0, np.pi, n_freq)
    offs = np.arange(k) - k // 2
    col_taps = taps.sum(axis=0)                # k_y = 0 cut: sum over rows
    resp = np.zeros(n_freq, dtype=np.complex128)
    for j, ox in enumerate(offs):
        resp += col_taps[j] * np.exp(-1j * ks * ox)
    return np.abs(1.0 + resp)


# ---------------------------------------------------------------------------
# Energy spectrum
# ---------------------------------------------------------------------------

@torch.no_grad()
def energy_spectrum(field: torch.Tensor) -> np.ndarray:
    """Radially-binned E(k) of a [C, H, W] or [B, C, H, W] field."""
    if field.dim() == 3:
        field = field.unsqueeze(0)
    B, C, H, W = field.shape
    fft = torch.fft.rfft2(field.float(), norm='ortho').abs().pow(2)
    ky = torch.fft.fftfreq(H, device=field.device) * H
    kx = torch.fft.rfftfreq(W, device=field.device) * W
    K = (ky[:, None] ** 2 + kx[None, :] ** 2).sqrt().round().long()
    K = K.clamp_max(min(H, W) // 2)
    n_shells = int(K.max().item()) + 1
    spec = torch.zeros(n_shells, device=field.device, dtype=fft.dtype)
    spec.scatter_add_(0, K.flatten().expand(B * C, -1).flatten(),
                      fft.flatten())
    return (spec / (B * C)).cpu().numpy()


# ---------------------------------------------------------------------------
# Context swap
# ---------------------------------------------------------------------------

@torch.no_grad()
def context_swap_delta(model, batch_a: dict, batch_b: dict, device,
                       n_steps: int = 10, dx: float = 1.0) -> float:
    """Mean |rollout(q_a, c_a) - rollout(q_a, c_b)| — how much swapping the
    context of a different system changes the prediction.  ~0 means the model
    ignores c (ablation-7 behaviour in a model that should not show it)."""
    def _ctx(batch):
        context = batch['context'].to(device)
        mask = batch['mask'].to(device)
        n = int(batch['n_ctx'].max().item())
        return [context[:, i] for i in range(max(1, n))], mask, float(batch['dt'])

    ctx_a, mask_a, dt = _ctx(batch_a)
    ctx_b, _, _ = _ctx(batch_b)
    hist = batch_a['history'].to(device)
    q0 = batch_a['query'][:, 0].to(device)

    outs = []
    for ctx in (ctx_a, ctx_b):
        c_g, c_s, _, _ = model.encode_context(ctx, dt, dx, mask=mask_a,
                                              sample=False)
        h = model.init_hidden(hist, c_g, dx)
        q = q0
        for _ in range(n_steps):
            q, h, _ = model.step(q, h, c_g, c_s, dt, dx, mask_a)
        outs.append(q)
    return float((outs[0] - outs[1]).abs().mean().item())
