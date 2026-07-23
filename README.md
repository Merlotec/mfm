# MFM — In-Context Dual-Stream Canvas–Latent CFD Surrogate

A conditional operator surrogate for 2D compressible Navier–Stokes over a
parametric family of systems.  Given a short observed evolution of a system it
has never seen, it infers the governing dynamics from that context and
continues the rollout.

Three streams, factorised by what each is invariant to:

| stream | varies over | encodes | shape |
|---|---|---|---|
| `u` canvas | space, time | the **state** — full res, never compressed | `(B, 16, 128, 128)` |
| `h` latent | time | the **memory** — closure / history | `(B, 256, 32, 32)` |
| `c` context | fixed per episode | the **operator** — which PDE / BCs | `c_g (B, 512)` + `c_s (B, 32, 128, 128)` |

Core mechanics:

- **Squeeze, not encode** — `(B,4,256,256) → (B,16,128,128)` via pixel-unshuffle.
  Exactly lossless and invertible; the fine state is never absent, so
  compression and fidelity stop being adversarial.
- **Read = pool(f(u))** — nonlinear invariants (vorticity, strain, `u_i u_j`,
  Leonard-style subgrid stress) *before* pooling, so fine-scale statistics
  survive the low-pass.  The read queries `u`; it never transforms it.
- **Write = predicted stencil, flux form** — the latent emits operator
  coefficients (never a field to add); face fluxes + divergence give exact
  conservation by telescoping.  Runs as a correction to a differentiable
  context-aware MUSCL baseline.
- **Context as hypernetwork** — `c_g` generates a low-rank (LoRA-style) update
  to the operator decoder's weights: context selects *which* member of the
  operator family, matching the mathematical structure of a
  variable-coefficient PDE.
- **Bayesian context** — `q(c|C) = N(μ, σ²)`; σ shrinks with context size,
  under-determined systems get honest uncertainty, and sampling `c` gives
  operator-ambiguity ensembles.

## Layout

```
mfm/
  mfm/
    config.py         MFMConfig + the ablation table (design §12)
    physics.py        EOS, invertible squeeze, hard constraints (§8)
    features.py       shared nonlinear feature bank (§5, §3.3)
    muscl.py          differentiable MUSCL/Rusanov baseline (§7.3)
    context.py        ContextEncoder (c_g + c_s, Bayesian head) / GivenContext
    latent.py         NonlinearPooledRead / GatedLatentEvolve / InitLatent (§5–6)
    write.py          HyperDecode (LoRA hypernetwork) + KernelWrite (§7)
    model.py          MFM: the assembled per-step loop (§4)
    losses.py         FluidLoss + band-weighted SpectralLoss + KL (§10)
    discriminator.py  context-conditioned GAN discriminator
    data.py           episodic dataset over fvm_gen output (§10)
    trainer.py        training step + GAN curriculum
    diagnostics.py    linear probe, posterior width, transfer fn, swap (§11)
    distributed.py    DDP helpers (CUDA/XPU/MPS; ported from hfm)
  scripts/
    train.py          staged-curriculum training (--ablation N)
    diagnose.py       run the §11 diagnostics on a checkpoint
  infer.py            rollout + viewer-compatible output
  hyperparams.json
```

## Data

Generate with the existing sweep tooling (from `flsim/`):

```
FVM_DEVICE=cuda python fvm_model/fvm_gen/run_gen.py fvm_model/fvm_gen/gen.json
```

Output lands in `data/fvm_gen_v2/mesh_<uid>/run_XXXX_<uid>/t_*.npz` with a
`params.json` per run — exactly what `mfm/data.py` consumes.  For the context
mechanism to have anything to learn the parameter ranges must be wide enough
that the ensemble-mean prediction is bad for every member (design §9); the
default `gen.json` sweeps viscosity/γ/BCs log-uniformly, which qualifies.

Episodes: N ∈ {1..N_max} context trajectories + one query from the same
system, query IC/segment disjoint from the context (never its future).  The
test split holds out whole *systems*, not trajectories.  Frames stay in
physical units — per-trajectory normalisation would erase the amplitude signal
`c` must infer (§3.5).

## Train

```
cd mfm
python scripts/train.py --data ../data/fvm_gen_v2
python scripts/train.py --ablation 7        # no context (c = 0)
python scripts/train.py --ablation 8        # context given as true params
```

Curriculum stages advance by global step (`hyperparams.json`):
1-step teacher-forced → pushforward (≤4) → full horizon with N ~ U →
on-policy noise.  GAN switches on at `gan_start_step` with the discriminator
conditioned on `c` (an unconditional one fights the context mechanism).

Ablations (`--ablation N`, design §12): 0 MUSCL-only, 2 additive write,
3 linear read, 4 no spectral loss, 5 no latent, 6 1-step training,
7 no context, 8 context given, 9 concat instead of hypernetwork,
10 no `c_s`, 12 full model.  (7) vs (12) is the in-context headline;
(8) upper-bounds it.

## Diagnose (build these before believing any rollout metric)

```
python scripts/diagnose.py --checkpoint checkpoints/train_step010000.pt \
                           --data ../data/fvm_gen_v2 --probe --transfer --swap
```

- **Linear probe** — R² of `c_g` → each true parameter, per context size N.
  Near-zero R² on viscosity means the window is too short or the parameter is
  unidentifiable; fix identifiability before anything else.
- **Posterior width vs N** — must fall monotonically; flat = dead context path.
- **Stencil transfer function** — `|1 + Θ̂(k)|` per write; below 1 at high k
  means that write attenuates, visible long before step-200 blur.
- **Context swap** — swapping `c` between systems must change the rollout.

## Infer / view

```
python infer.py --checkpoint checkpoints/train_step010000.pt \
                --data-dir ../data/fvm_gen_v2 --out-dir out/infer --spectra
python ../fvm_model/fvm_viewer/viewer.py ../data/fvm_gen_v2 -c out/infer/viewer
```

## Claims discipline (design §14)

This is a conditional operator surrogate over a specified parametric family —
not a foundation model.  It identifies a member of the training family; no
weights update at inference (in-context, not few-shot fine-tuning).  The
squeeze is lossless and the flux-form write is *conservative and spectrally
non-truncating* — not lossless (learned diffusion is expressible; the spectral
loss and the transfer-function diagnostic close that gap).
