"""
The shared nonlinear feature bank (design §5, §3.3).

Both the latent read and the context encoder describe fields through this one
vocabulary — sharing it means the context and the running state are expressed
in the same terms, which makes operator conditioning far easier to learn than
if the two paths invented separate representations.

Ordering is load-bearing:

    tau = pool( f(u) )     yes
    tau = f( pool(u) )     no

Pooling is linear and linear operators cannot move energy between wavenumbers:
a fine oscillation has pool(u) ~ 0.  But pool(u^2) is its local energy —
squaring is convolution in Fourier space, so modes at k1 and k2 produce
content at k1 - k2, which survives pooling.  The nonlinearity demodulates: it
carries the envelope of fine structure down to wavenumbers the latent can see.

The invariants are the classical resolved-scale quantities (vorticity, strain
invariant, velocity products) — pool(u_i u_j) - pool(u_i) pool(u_j) is the
Leonard decomposition verbatim, so the read computes an LES-style subgrid
statistic, not an architectural trick.
"""

import torch

from .physics import cons_to_prim, pressure, grad


# feats channel count for n_phys=4 inputs (see build_features)
N_FEATURES = 17


def build_features(q: torch.Tensor, C_v, gamma, dx: float = 1.0,
                   nonlinear: bool = True) -> torch.Tensor:
    """Nonlinear invariant bank of a conserved-variable field.

    q: [B, 4, H, W] (physical units).  Returns [B, N_FEATURES, H, W].

    With nonlinear=False (ablation 3) every derived channel is zeroed, leaving
    only the raw field: pooling then sees nothing the low-pass keeps, which is
    exactly the failure the ablation is meant to expose.
    """
    B, _, H, W = q.shape
    w = cons_to_prim(q, C_v)
    vx, vy = w[:, 0:1], w[:, 1:2]
    rho = w[:, 2:3]

    if not nonlinear:
        zeros = q.new_zeros(B, N_FEATURES - 4, H, W)
        return torch.cat([q, zeros], dim=1)

    dvx_dx, dvx_dy = grad(vx, dx)
    dvy_dx, dvy_dy = grad(vy, dx)
    drho_dx, drho_dy = grad(rho, dx)

    # velocity products (subgrid-stress ingredients)
    uu, vv, uv = vx * vx, vy * vy, vx * vy

    # gradient magnitude, vorticity, strain invariant, divergence
    grad_v_sq = dvx_dx ** 2 + dvx_dy ** 2 + dvy_dx ** 2 + dvy_dy ** 2
    omega = dvy_dx - dvx_dy
    S_sq = dvx_dx ** 2 + dvy_dy ** 2 + 0.5 * (dvx_dy + dvy_dx) ** 2
    div_v = dvx_dx + dvy_dy

    # density gradient energy + pressure and its gradient
    grad_rho_sq = drho_dx ** 2 + drho_dy ** 2
    p = pressure(q, C_v, gamma)
    dp_dx, dp_dy = grad(p, dx)

    # dissipation proxy: |S|^2 weighted by density
    diss = rho * S_sq

    return torch.cat([
        q,                                # 4  raw conserved state
        uu, vv, uv,                       # 3  u_i u_j
        grad_v_sq,                        # 1  |grad v|^2
        omega, omega ** 2,                # 2  vorticity, enstrophy density
        S_sq,                             # 1  S_ij S_ij
        div_v,                            # 1  compressibility
        grad_rho_sq,                      # 1  grad(rho) . grad(rho)
        p, dp_dx, dp_dy,                  # 3  pressure and its gradient
        diss,                             # 1  dissipation proxy
    ], dim=1)                             # -> 17 channels


def transition_features(q0: torch.Tensor, q1: torch.Tensor, C_v, gamma,
                        dt: float, dx: float = 1.0,
                        nonlinear: bool = True) -> torch.Tensor:
    """Feature bank for one observed transition (design §3.3).

    The identifying signal lives in the transitions, not the states — viscosity
    is visible in how energy decays, not in any single snapshot.  Concatenates
    invariants of q0 with the finite differences in time.

    Returns [B, N_FEATURES + 8, H, W].
    """
    f0 = build_features(q0, C_v, gamma, dx, nonlinear)
    d = q1 - q0
    return torch.cat([f0, d, d / max(dt, 1e-8)], dim=1)


N_TRANSITION_FEATURES = N_FEATURES + 8
