"""
Differentiable MUSCL-style finite-volume baseline on the pixel grid.

The network runs as a correction to this classical right-hand side
(design §7.3):

    q^{n+1} = q^n + dt * RHS_MUSCL(q^n ; c_g) + dt * div F_NN(u, h, c)

RHS_MUSCL takes the *inferred / given* physical parameters (gamma, C_v,
viscosity) from c_g, so the classical baseline itself is context-aware and the
network only has to correct the residual: guaranteed-stable fallback,
meaningful zero baseline, clean story.

Scheme: MUSCL reconstruction with a minmod limiter + local Lax–Friedrichs
(Rusanov) fluxes, plus a Laplacian viscous term.  Everything is closed-form
tensor algebra, so it is exactly differentiable and runs inside the training
graph.  It is deliberately simple — it is a baseline and a stabiliser, not a
replica of the unstructured solver that generated the data.

Boundary handling: the geometry mask `m` (1 = fluid) zeroes fluxes through
masked faces (zero mass flux through walls) and the correction re-imposes
no-slip inside obstacles after each update.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from .physics import cons_to_prim, prim_to_cons, _b


def _minmod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.sign(a) + torch.sign(b)) * torch.minimum(a.abs(), b.abs())


def _pad(q: torch.Tensor, n: int = 1) -> torch.Tensor:
    return F.pad(q, (n, n, n, n), mode='replicate')


def _flux_x(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Euler flux in x for conserved q = (m_x, m_y, rho, E)."""
    mx, my, rho, E = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    vx = mx / rho.clamp_min(1e-6)
    return torch.cat([mx * vx + p, my * vx, mx, (E + p) * vx], dim=1)


def _flux_y(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    mx, my, rho, E = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    vy = my / rho.clamp_min(1e-6)
    return torch.cat([mx * vy, my * vy + p, my, (E + p) * vy], dim=1)


def _pressure_speed(q: torch.Tensor, C_v, gamma):
    """(p, |v| + a) with clamped positivity, for fluxes and the CFL bound."""
    w = cons_to_prim(q, C_v)
    g = _b(gamma, q)
    cv = _b(C_v, q)
    R = cv * (g - 1.0)
    rho = w[:, 2:3].clamp_min(1e-6)
    T = w[:, 3:4].clamp_min(1e-6)
    p = R * rho * T
    a = (g * R * T).sqrt()
    speed = w[:, 0:2].norm(dim=1, keepdim=True) + a
    return p, speed


def muscl_rhs(q: torch.Tensor, C_v, gamma, viscosity=0.0, dx: float = 1.0,
              mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """dq/dt from MUSCL/minmod reconstruction + Rusanov fluxes.

    q:    [B, 4, H, W] conserved, physical units
    mask: [B or 1, 1, H, W], 1 = fluid.  Fluxes through faces with a masked
          neighbour are zeroed (no mass/energy exchange with obstacles).
    """
    qp = _pad(q, 2)

    # limited slopes per direction
    dqx = _minmod(qp[..., 1:-1, 1:-1] - qp[..., 1:-1, :-2],
                  qp[..., 1:-1, 2:] - qp[..., 1:-1, 1:-1])          # on padded-1 grid
    dqy = _minmod(qp[..., 1:-1, 1:-1] - qp[..., :-2, 1:-1],
                  qp[..., 2:, 1:-1] - qp[..., 1:-1, 1:-1])
    qc = qp[..., 1:-1, 1:-1]                                        # [B, 4, H+2, W+2]

    # face states: L/R at x-faces (between column i and i+1 of the padded-1 grid)
    qL_x = (qc + 0.5 * dqx)[..., 1:-1, :-1]
    qR_x = (qc - 0.5 * dqx)[..., 1:-1, 1:]
    qL_y = (qc + 0.5 * dqy)[..., :-1, 1:-1]
    qR_y = (qc - 0.5 * dqy)[..., 1:, 1:-1]

    def rusanov(qL, qR, fdir):
        pL, sL = _pressure_speed(qL, C_v, gamma)
        pR, sR = _pressure_speed(qR, C_v, gamma)
        smax = torch.maximum(sL, sR)
        return 0.5 * (fdir(qL, pL) + fdir(qR, pR)) - 0.5 * smax * (qR - qL)

    Fx = rusanov(qL_x, qR_x, _flux_x)      # [B, 4, H, W+1] fluxes at x-faces
    Fy = rusanov(qL_y, qR_y, _flux_y)      # [B, 4, H+1, W]

    if mask is not None:
        m = mask.float()
        mp = _pad(m, 1)[..., 1:-1, :]      # pad in x only
        face_open_x = mp[..., :-1] * mp[..., 1:]        # [*, 1, H, W+1]
        mp = _pad(m, 1)[..., :, 1:-1]
        face_open_y = mp[..., :-1, :] * mp[..., 1:, :]  # [*, 1, H+1, W]
        Fx = Fx * face_open_x
        Fy = Fy * face_open_y

    rhs = -((Fx[..., 1:] - Fx[..., :-1]) + (Fy[..., 1:, :] - Fy[..., :-1, :])) / dx

    # viscous term: Laplacian diffusion on momentum and energy
    visc = _b(viscosity, q)
    if torch.is_tensor(viscosity) or float(viscosity) > 0.0:
        qpp = _pad(q, 1)
        lap = (qpp[..., 1:-1, 2:] + qpp[..., 1:-1, :-2] + qpp[..., 2:, 1:-1]
               + qpp[..., :-2, 1:-1] - 4 * q) / dx ** 2
        rhs = rhs + visc * lap

    if mask is not None:
        rhs = rhs * mask.float()
    return rhs


def muscl_step(q: torch.Tensor, dt: float, C_v, gamma, viscosity=0.0,
               dx: float = 1.0, mask: Optional[torch.Tensor] = None,
               cfl: float = 0.4, max_substeps: int = 4) -> torch.Tensor:
    """Advance q by dt with CFL-limited RK2 substeps.  Fully differentiable.

    The frame interval of the dataset is generally much larger than the stable
    explicit step, so this substeps up to `max_substeps` times; beyond that it
    accepts the CFL violation rather than exploding the graph depth — the
    network correction is trained to absorb the residual.
    """
    with torch.no_grad():
        _, speed = _pressure_speed(q, C_v, gamma)
        smax = speed.max().clamp_min(1e-6)
    # A non-finite smax means the state has already blown up; fall back to the
    # full substep budget rather than crashing on int(NaN/inf).  In the normal
    # path enforce_constraints (after every write) keeps q finite, so this is
    # belt-and-braces for callers that step raw, unconstrained states.
    if torch.isfinite(smax):
        n_sub = min(max_substeps, max(1, int(dt * float(smax) / (cfl * dx)) + 1))
    else:
        n_sub = max_substeps
    h = dt / n_sub
    for _ in range(n_sub):
        k1 = muscl_rhs(q, C_v, gamma, viscosity, dx, mask)
        q_mid = q + h * k1
        k2 = muscl_rhs(q_mid, C_v, gamma, viscosity, dx, mask)
        q = q + 0.5 * h * (k1 + k2)
    return q


def apply_wall_bc(q: torch.Tensor, mask: Optional[torch.Tensor], C_v) -> torch.Tensor:
    """No-slip inside obstacles: zero momentum, keep rho/T (design §7.5).

    Applied at the write, not as a soft hint — learned boundary treatment is a
    large fraction of long-rollout instability and unnecessary when m is known.
    """
    if mask is None:
        return q
    m = mask.float()
    w = cons_to_prim(q, C_v)
    vx, vy, rho, T = w[:, 0:1], w[:, 1:2], w[:, 2:3], w[:, 3:4]
    w_bc = torch.cat([vx * m, vy * m, rho, T], dim=1)
    return prim_to_cons(w_bc, C_v)
