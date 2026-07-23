"""
MFM inference: load a checkpoint, encode context from observed frames, roll
the model forward, and save outputs consumable by fvm_model/fvm_viewer:

    out/infer/<run_name>/frames_gt_phys.npy   [T, 4, H, W] primitives (Vx, Vy, rho, T)
    out/infer/<run_name>/frames_pred_phys.npy
    out/infer/viewer/<run_name>/t_*.npz       grid/t/is_seed  (viewer -c format)
    out/infer/<run_name>/images/              side-by-side PNGs

Compare in the viewer with:
    python ../fvm_model/fvm_viewer/viewer.py <data_dir> -c out/infer/viewer

Usage:
    python infer.py --checkpoint checkpoints/train_step010000.pt \
                    --data-dir   ../data/fvm_gen_v2 \
                    --out-dir    out/infer
"""

import argparse
import os
import sys
from pathlib import Path

# MPS is missing aten::vdot (spectral_norm's power iteration); fall back per-op.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mfm import MFM, MFMConfig
from mfm.data import (discover_systems, build_renderer, load_pixel_mask,
                      render_prim_frame, prims_grid_to_cons)
from mfm.physics import cons_to_prim
from mfm.model import params_to_vector
from mfm.diagnostics import energy_spectrum

CHANNEL_NAMES = ['Vx', 'Vy', 'rho', 'T']


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def save_viewer_frames(gt_prim: np.ndarray, pred_prim: np.ndarray,
                       timestamps: list, n_seed: int, run_name: str,
                       viewer_dir: Path):
    """t_*.npz files in the format expected by fvm_viewer/viewer.py -c."""
    run_dir = viewer_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    for i, ts in enumerate(timestamps):
        if i < n_seed:
            grid, is_seed = gt_prim[i], True
        else:
            grid, is_seed = pred_prim[i - n_seed], False
        np.savez(run_dir / f't_{ts:.4g}.npz', grid=grid.astype(np.float32),
                 t=np.float32(ts), is_seed=np.bool_(is_seed))
    print(f'  Saved {len(timestamps)} viewer frames -> {run_dir}')


def save_images(gt: np.ndarray, pred: np.ndarray, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('  matplotlib not available — skipping PNGs')
        return
    img_dir = out_dir / 'images'
    img_dir.mkdir(exist_ok=True)
    T, C = gt.shape[:2]
    for t in range(T):
        for c in range(C):
            _, axes = plt.subplots(1, 3, figsize=(14, 4))
            vmin, vmax = gt[t, c].min(), gt[t, c].max()
            axes[0].imshow(gt[t, c], vmin=vmin, vmax=vmax, cmap='RdBu_r')
            axes[1].imshow(pred[t, c], vmin=vmin, vmax=vmax, cmap='RdBu_r')
            err = np.abs(gt[t, c] - pred[t, c])
            axes[2].imshow(err, cmap='hot')
            axes[0].set_title(f'GT — {CHANNEL_NAMES[c]}')
            axes[1].set_title(f'Pred — {CHANNEL_NAMES[c]}')
            axes[2].set_title(f'|err| max={err.max():.3f}')
            for ax in axes:
                ax.axis('off')
            plt.suptitle(f't={t}  {CHANNEL_NAMES[c]}')
            plt.tight_layout()
            plt.savefig(img_dir / f't{t:03d}_ch{c}_{CHANNEL_NAMES[c]}.png',
                        dpi=100, bbox_inches='tight')
            plt.close()
    print(f'  Saved {T * C} images -> {img_dir}')


def main():
    p = argparse.ArgumentParser(description='MFM inference')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out-dir', default='out/infer')
    p.add_argument('--n-predict', type=int, default=20)
    p.add_argument('--n-context', type=int, default=None,
                   help='Context trajectories/segments (default cfg.n_ctx_max)')
    p.add_argument('--seq-start', type=int, default=None)
    p.add_argument('--first-frame', type=int, default=20)
    p.add_argument('--max-runs', type=int, default=8)
    p.add_argument('--no-images', action='store_true')
    p.add_argument('--spectra', action='store_true',
                   help='Save E(k) at rollout steps 1/10/.../end vs ground truth')
    args = p.parse_args()

    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Device: {device}\nOut dir: {out_dir}')

    print(f'\nLoading checkpoint: {args.checkpoint}')
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg: MFMConfig = ckpt['cfg']
    print(f"  step={ckpt.get('global_step', '?')}  context={cfg.context_mode}")

    model = MFM(cfg).to(device)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if unexpected:
        print(f'  [warn] unexpected keys: {unexpected}')
    if missing:
        print(f'  [warn] missing keys: {missing}')
    model.eval()

    systems = discover_systems(Path(args.data_dir), args.first_frame)
    print(f'\nFound {len(systems)} systems')
    n_ctx = args.n_context or cfg.n_ctx_max
    L, k = cfg.ctx_len, cfg.h_history

    for si, rec in enumerate(systems[:args.max_runs]):
        run_name = rec.run_dirs[0].name
        print(f'[{si + 1}] {run_name}')
        renderer = build_renderer(rec.mesh_dir, (cfg.img_size,) * 2)
        mask = load_pixel_mask(rec.mesh_dir, renderer,
                               (cfg.img_size,) * 2).to(device)
        C_v = float(rec.params.get('C_v', 2.0))
        files = rec.frames[0]

        need = n_ctx * L + k + args.n_predict
        if len(files) < need:
            print(f'  [skip] only {len(files)} frames, need {need}')
            continue
        start = args.seq_start if args.seq_start is not None \
            else max(0, (len(files) - need) // 2)

        def load(a, b):
            w = torch.stack([render_prim_frame(files[i], renderer)
                             for i in range(a, b)])
            return prims_grid_to_cons(w, C_v).unsqueeze(0).to(device)

        # context = leading segments (prefix regime — the deployment mode)
        ctx = [load(start + i * L, start + (i + 1) * L) for i in range(n_ctx)]
        h0 = start + n_ctx * L
        history = load(h0, h0 + k)
        q_start = h0 + k - 1
        gt = load(q_start, q_start + 1 + args.n_predict)[0]     # [1+P, 4, H, W]

        with torch.no_grad():
            preds = model.rollout(
                gt[0:1], history, ctx, args.n_predict, rec.dt, 1.0,
                mask=mask,
                given_params=params_to_vector(rec.params, device).unsqueeze(0)
                if cfg.context_mode == 'given' else None)[0]

        # conserved -> primitives for the viewer (Vx, Vy, rho, T)
        gt_prim = cons_to_prim(gt[1:], C_v).cpu().numpy()
        pred_prim = cons_to_prim(preds, C_v).cpu().numpy()
        # seed frames: the observed GT run-up (context + history + q0)
        seed_prim = cons_to_prim(load(start, q_start + 1)[0], C_v).cpu().numpy()

        m_np = mask.cpu().numpy()[0]
        gt_prim, pred_prim, seed_prim = (a * m_np for a in
                                         (gt_prim, pred_prim, seed_prim))

        run_out = out_dir / run_name
        run_out.mkdir(parents=True, exist_ok=True)
        np.save(run_out / 'frames_gt_phys.npy', gt_prim)
        np.save(run_out / 'frames_pred_phys.npy', pred_prim)

        for t in range(min(5, args.n_predict)):
            mae = np.abs(gt_prim[t] - pred_prim[t]).mean()
            print(f'  t={t + 1:3d}  MAE={mae:.5f}')

        ts = [float(f.stem[2:]) for f in files[start:q_start + 1 + args.n_predict]]
        n_seed = len(ts) - args.n_predict          # == q_start - start + 1
        save_viewer_frames(seed_prim, pred_prim, ts, n_seed, run_name,
                           out_dir / 'viewer')

        if args.spectra:
            steps = sorted({1, min(10, args.n_predict),
                            args.n_predict})
            spec = {f'pred_t{s}': energy_spectrum(preds[s - 1]) for s in steps}
            spec |= {f'gt_t{s}': energy_spectrum(gt[s]) for s in steps}
            np.savez(run_out / 'spectra.npz', **spec)
            print(f'  Saved spectra -> {run_out / "spectra.npz"}')

        if not args.no_images:
            save_images(gt_prim, pred_prim, run_out)
        print(f'  Saved -> {run_out}')

    print(f'\nDone.  Viewer output -> {out_dir / "viewer"}')
    print(f'View:  python ../fvm_model/fvm_viewer/viewer.py {args.data_dir} '
          f'-c {out_dir / "viewer"}')


if __name__ == '__main__':
    main()
