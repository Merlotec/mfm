"""
Physical variables, the invertible squeeze, and the closed-form hard constraints.

Variable conventions follow the FVM solver exactly, so nothing is silently
re-ordered between the dataset and the model:

    primitives   w = (v_x, v_y, rho, T)          <- what t_*.npz stores
    conserved    q = (rho v_x, rho v_y, rho, E)  <- what the model evolves
    E = rho (C_v T + 1/2 |v|^2)
    p = R rho T,   R = C_v (gamma - 1)
    a = sqrt(gamma R T)

The model works in conserved variables because the write is flux-form: the
divergence of a face flux telescopes to exact conservation only for conserved
quantities.  Physical units are preserved end to end — per-trajectory
normalisation would destroy the amplitude information the context must infer
(design §3.5), so the only standardisation lives inside the feature bank and
uses one fixed global scale.
"""

from typing import Tuple, Union

import torch
import torch.nn.functional as F

PRIM_NAMES = ['Vx', 'Vy', 'rho', 'T']
CONS_NAMES = ['rho_vx', 'rho_vy', 'rho', 'E']

Scalar = Union[float, torch.Tensor]


def _b(x: Scalar, ref: torch.Tensor) -> torch.Tensor:
    """Broadcast a scalar or per-sample vector to [B or 1, 1, 1, 1]."""
    if not torch.is_tensor(x):
        x = torch.as_tensor(float(x), device=ref.device, dtype=ref.dtype)
    else:
        x = x.to(ref.device, ref.dtype)
    if x.dim() == 0:
        return x.view(1, 1, 1, 1)
    if x.dim() == 1:
        return x.view(-1, 1, 1, 1)
    return x


# ---------------------------------------------------------------------------
# Invertible squeeze  (RealNVP / Glow / i-RevNet)
# ---------------------------------------------------------------------------

def squeeze2d(x: torch.Tensor, r: int = 2) -> torch.Tensor:
    """[B, C, H, W] -> [B, C r^2, H/r, W/r].  Exactly lossless, exactly invertible.

    Folds spatial extent into channel width: 4x fewer tokens, 16x cheaper
    attention, higher arithmetic intensity, nothing discarded.  Preferred over
    any learned lift precisely because there is no manifold anywhere in it.
    """
    return F.pixel_unshuffle(x, r)


def unsqueeze2d(x: torch.Tensor, r: int = 2) -> torch.Tensor:
    """Inverse of `squeeze2d`."""
    return F.pixel_shuffle(x, r)


# ---------------------------------------------------------------------------
# Equation of state
# ---------------------------------------------------------------------------

def prim_to_cons(w: torch.Tensor, C_v: Scalar) -> torch.Tensor:
    """(v_x, v_y, rho, T) -> (rho v_x, rho v_y, rho, E)."""
    cv = _b(C_v, w)
    vx, vy, rho, T = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
    cv_ = cv[:, 0]
    E = rho * (cv_ * T + 0.5 * (vx ** 2 + vy ** 2))
    return torch.stack([rho * vx, rho * vy, rho, E], dim=1)


def cons_to_prim(q: torch.Tensor, C_v: Scalar, rho_min: float = 1e-6) -> torch.Tensor:
    """(rho v_x, rho v_y, rho, E) -> (v_x, v_y, rho, T)."""
    cv = _b(C_v, q)[:, 0]
    mx, my, rho, E = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rho_s = rho.clamp_min(rho_min)
    vx, vy = mx / rho_s, my / rho_s
    T = (E / rho_s - 0.5 * (vx ** 2 + vy ** 2)) / cv
    return torch.stack([vx, vy, rho, T], dim=1)


def pressure(q: torch.Tensor, C_v: Scalar, gamma: Scalar,
             rho_min: float = 1e-6) -> torch.Tensor:
    """p = R rho T from conserved variables.  Returns [B, 1, H, W]."""
    w = cons_to_prim(q, C_v, rho_min)
    R = _b(C_v, q)[:, 0] * (_b(gamma, q)[:, 0] - 1.0)
    return (R * w[:, 2] * w[:, 3]).unsqueeze(1)


def sound_speed(q: torch.Tensor, C_v: Scalar, gamma: Scalar,
                T_min: float = 1e-6) -> torch.Tensor:
    """a = sqrt(gamma R T).  Returns [B, 1, H, W]."""
    w = cons_to_prim(q, C_v)
    g = _b(gamma, q)[:, 0]
    R = _b(C_v, q)[:, 0] * (g - 1.0)
    return (g * R * w[:, 3].clamp_min(T_min)).sqrt().unsqueeze(1)


# ---------------------------------------------------------------------------
# Hard constraints  (design §8)
# ---------------------------------------------------------------------------

def enforce_constraints(q: torch.Tensor, C_v: Scalar,
                        rho_min: float = 1e-3, T_min: float = 1e-2) -> torch.Tensor:
    """Clamp density and pressure, then re-derive E for consistency.

    Cheap, closed-form, no learning, and it catches the excursions that actually
    blow up a rollout.  Any learned projection belongs *on top of* this: exact
    projections bound the damage and leave the network the far better-posed
    residual problem.  p >= p_min is imposed as T >= T_min, which is the same
    condition at fixed rho (p = R rho T) and does not need R.

    A NaN/inf is the *ultimate* excursion, and clamp() cannot remove it
    (clamp_min(nan) == nan), so the state is sanitised to finite values BEFORE
    clamping.  Without this a single diverged step propagates NaN through the
    whole rollout — and downstream code such as the MUSCL CFL substep count
    (int(dt*smax/...)) then crashes on int(NaN) instead of degrading gracefully.
    """
    q = torch.nan_to_num(q, nan=0.0, posinf=1e6, neginf=-1e6)
    w = cons_to_prim(q, C_v, rho_min)
    vx, vy, rho, T = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
    rho = rho.clamp_min(rho_min)
    T = T.clamp_min(T_min)
    return prim_to_cons(torch.stack([vx, vy, rho, T], dim=1), C_v)


# ---------------------------------------------------------------------------
# Finite differences on the uniform pixel grid
# ---------------------------------------------------------------------------

def grad(f: torch.Tensor, dx: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Central differences with replicate padding.  f: [B, C, H, W]."""
    fp = F.pad(f, (1, 1, 1, 1), mode='replicate')
    df_dx = (fp[..., 1:-1, 2:] - fp[..., 1:-1, :-2]) / (2 * dx)
    df_dy = (fp[..., 2:, 1:-1] - fp[..., :-2, 1:-1]) / (2 * dx)
    return df_dx, df_dy


def shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate a field by (dy, dx) cells with replicate boundary handling."""
    if dy == 0 and dx == 0:
        return x
    pad = (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0))
    xp = F.pad(x, pad, mode='replicate')
    H, W = x.shape[-2:]
    # After padding, the source window starts at the offset that realises the shift.
    top = pad[2] + dy
    left = pad[0] + dx
    return xp[..., top:top + H, left:left + W]
