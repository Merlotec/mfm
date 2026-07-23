"""
Run the design-§11 diagnostics on a trained checkpoint.

  --probe      linear probe: R^2(c_g -> parameter) per parameter, per context
               size N.  Build this FIRST — it converts the architectural claim
               into a measurement.
  --posterior  posterior width sigma(c) vs N (Bayesian context only)
  --transfer   stencil transfer function |1 + Theta_hat(k)| per write
  --swap       context-swap delta between the first two systems

Usage:
    python scripts/diagnose.py --checkpoint checkpoints/train_step010000.pt \
                               --data ../data/fvm_gen_v2 --probe --transfer
"""

import argparse
import os
import sys
from pathlib import Path

# MPS is missing aten::vdot (spectral_norm's power iteration); fall back per-op.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfm import MFM, MFMConfig
from mfm.data import EpisodeDataModule
from mfm.diagnostics import (linear_probe, posterior_width_vs_n,
                             stencil_transfer, context_swap_delta)


def main():
    p = argparse.ArgumentParser(description='MFM diagnostics')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--posterior', action='store_true')
    p.add_argument('--transfer', action='store_true')
    p.add_argument('--swap', action='store_true')
    p.add_argument('--n-episodes', type=int, default=64)
    p.add_argument('--out', type=Path, default=Path('out/diagnostics'))
    args = p.parse_args()

    device = (torch.device('cuda') if torch.cuda.is_available()
              else torch.device('mps') if torch.backends.mps.is_available()
              else torch.device('cpu'))
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg: MFMConfig = ckpt['cfg']
    model = MFM(cfg).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)

    dm = EpisodeDataModule(args.data, cfg, batch_size=1, num_workers=0,
                           episodes_per_system=4)
    dm.setup()
    dl = dm.train_dataloader()

    batches = []
    for i, b in enumerate(dl):
        if i >= args.n_episodes:
            break
        batches.append(b)

    if args.probe:
        print('\n== Linear probe: R^2(c_g -> parameter) per context size ==')
        results = {}
        for n in range(1, cfg.n_ctx_max + 1):
            c_gs, ps = [], []
            with torch.no_grad():
                for b in batches:
                    ctx = [b['context'][:, i].to(device) for i in range(n)]
                    mask = b['mask'].to(device)
                    c_g, _, mu, _ = model.encode_context(
                        ctx, float(b['dt']), 1.0, mask=mask, sample=False)
                    c_gs.append((mu if mu is not None else c_g).cpu())
                    ps.append(b['params'])
            r2 = linear_probe(torch.cat(c_gs), torch.cat(ps))
            results[n] = r2
            print(f'  N={n}: ' + '  '.join(f'{k}={v:+.3f}' for k, v in r2.items()))
        np.savez(args.out / 'linear_probe.npz',
                 **{f'N{n}_{k}': v for n, r in results.items()
                    for k, v in r.items()})
        print(f'  -> {args.out / "linear_probe.npz"}')
        print('  (near-zero R^2 on a parameter = context window too short OR '
              'genuinely unidentifiable — check before blaming the model)')

    if args.posterior:
        print('\n== Posterior width vs N ==')
        widths = posterior_width_vs_n(model, batches[:16], device)
        if not widths:
            print('  model is not Bayesian — skipped')
        else:
            for n, w in widths.items():
                print(f'  N={n}: sigma={w:.4f}')
            if list(widths.values()) != sorted(widths.values(), reverse=True):
                print('  [WARN] not monotonically decreasing — context path '
                      'may be dead')
            np.savez(args.out / 'posterior_width.npz',
                     n=list(widths.keys()), sigma=list(widths.values()))

    if args.transfer:
        print('\n== Stencil transfer function per write ==')
        b = batches[0]
        with torch.no_grad():
            ctx = [b['context'][:, i].to(device)
                   for i in range(int(b['n_ctx'].max()))]
            mask = b['mask'].to(device)
            c_g, c_s, _, _ = model.encode_context(ctx, float(b['dt']), 1.0,
                                                  mask=mask, sample=False)
            h = model.init_hidden(b['history'].to(device), c_g, 1.0)
            _, _, thetas = model.step(b['query'][:, 0].to(device), h, c_g, c_s,
                                      float(b['dt']), 1.0, mask,
                                      collect_theta=True)
        for i, th in enumerate(thetas):
            tf = stencil_transfer(th, cfg)
            lo, hi = tf[:len(tf) // 2].mean(), tf[len(tf) // 2:].mean()
            flag = '  <-- attenuating high k' if hi < 0.98 else ''
            print(f'  write {i}: |1+Theta_hat| low-k={lo:.4f} high-k={hi:.4f}{flag}')
            np.save(args.out / f'transfer_write{i}.npy', tf)

    if args.swap:
        print('\n== Context swap ==')
        if len(batches) < 2:
            print('  need >= 2 episodes')
        else:
            a, b2 = batches[0], batches[1]
            delta = context_swap_delta(model, a, b2, device)
            same = context_swap_delta(model, a, a, device)
            print(f'  |rollout(q_a, c_b) - rollout(q_a, c_a)| = {delta:.5f} '
                  f'(self-swap control: {same:.5f})')
            if delta < 1e-6:
                print('  [WARN] rollout unmoved by swapped context — the model '
                      'is not doing in-context learning')


if __name__ == '__main__':
    main()
