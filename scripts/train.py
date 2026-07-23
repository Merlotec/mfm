"""
MFM training with the staged curriculum (design §10, §15).

Stages advance by global step (boundaries in hyperparams.json):
    1: horizon 1, N = N_max      — sanity; c learns fast here
    2: horizon 2-4 pushforward   — h starts mattering
    3: full horizon, N ~ U       — h and c both earn their keep
    4: on-policy noise fine-tune — off-manifold calibration

Run from the mfm/ root:
    python scripts/train.py
    python scripts/train.py --data /path/to/dataset --ablation 7
    python scripts/train.py --resume            # picks latest train_step*.pt
"""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

# MPS is missing aten::vdot (spectral_norm's power iteration); fall back per-op.
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mfm import MFMConfig, MFMTrainer, apply_ablation
from mfm.data import EpisodeDataModule
from mfm.distributed import barrier, cleanup, init_distributed, is_main

_ROOT = Path(__file__).resolve().parents[1]
_DATA_ROOT = _ROOT.parent / 'data'
DEFAULT_DATA_DIR = _DATA_ROOT / 'fvm_gen_v2'
CKPT_DIR = _ROOT / 'checkpoints'
HYPERPARAMS = _ROOT / 'hyperparams.json'


def load_config(ablation: int | None):
    with open(HYPERPARAMS) as f:
        hp = json.load(f)
    m = {k: v for k, v in hp['model'].items() if not k.startswith('_')}
    cfg = MFMConfig(**{**m, 'write_after': tuple(m.get('write_after', (2, 5, 8)))})
    if ablation is not None:
        cfg = apply_ablation(cfg, ablation)
    cfg.validate()
    return cfg, hp['training'], hp.get('curriculum', {})


def stage_for_step(step: int, curriculum: dict, cfg) -> tuple[int, int, float]:
    """(stage, horizon, noise_std) for the current global step."""
    bounds = curriculum.get('stage_steps', [3000, 10000, 30000])
    if step < bounds[0]:
        return 1, 1, 0.0
    if step < bounds[1]:
        return 2, min(4, cfg.rollout_horizon), 0.0
    if step < bounds[2]:
        return 3, cfg.rollout_horizon, 0.0
    return 4, cfg.rollout_horizon, curriculum.get('stage4_noise', 0.01)


def main():
    p = argparse.ArgumentParser(description='Train MFM')
    p.add_argument('--data', type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument('--ablation', type=int, default=None,
                   help='Ablation number from the design table (see config.ABLATIONS)')
    p.add_argument('--resume', type=str, default=None, nargs='?', const='latest')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--log-every', type=int, default=20)
    p.add_argument('--ckpt-every', type=int, default=1000)
    args = p.parse_args()

    rank, world, local, device = init_distributed()
    if is_main():
        print(f'World size: {world}   device: {device}')

    cfg, train_hp, curriculum = load_config(args.ablation)
    n_epochs = args.epochs or train_hp['n_epochs']

    dm = EpisodeDataModule(
        data_dir=args.data, cfg=cfg,
        batch_size=train_hp['batch_size'],
        num_workers=train_hp.get('num_workers', 4),
        holdout_frac=train_hp.get('holdout_frac', 0.1),
        episodes_per_system=train_hp.get('episodes_per_system', 8),
        resolution=cfg.img_size,
    )
    dm.setup()

    trainer = MFMTrainer(
        cfg,
        lr=train_hp['lr'],
        weight_decay=train_hp['weight_decay'],
        gan_start_step=train_hp.get('gan_start_step', 10_000),
        gan_ramp_steps=train_hp.get('gan_ramp_steps', 2_000),
        cosine_t_max=train_hp.get('cosine_t_max', 50_000),
        channel_std=dm.std,
    ).to(device)

    if args.resume == 'latest':
        cands = sorted(CKPT_DIR.glob('train_step*.pt'))
        if not cands:
            print(f'No train_step checkpoints in {CKPT_DIR}')
            sys.exit(1)
        args.resume = str(cands[-1])
        print(f'Auto-selected checkpoint: {cands[-1].name}')
    if args.resume:
        print(f'Resuming from {args.resume}')
        trainer.load(args.resume)
    trainer.wrap_ddp(device)

    n_par = sum(p.numel() for p in trainer.model.parameters()) / 1e6
    n_disc = sum(p.numel() for p in trainer.discriminator.parameters()) / 1e6
    if is_main():
        print(f'Model:         {n_par:.1f}M params')
        print(f'Discriminator: {n_disc:.1f}M params')
        if args.ablation is not None:
            from mfm.config import ABLATIONS
            print(f'Ablation {args.ablation}: {ABLATIONS[args.ablation]["_name"]}')

    val_dl = dm.val_dataloader()
    train_dl = dm.train_dataloader()
    assert dm.train_set is not None
    steps_per_epoch = math.ceil(len(dm.train_set)
                                / (train_hp['batch_size'] * max(1, world)))
    start_epoch = trainer.global_step // max(1, steps_per_epoch)

    loss_csv = loss_writer = None
    if is_main():
        CKPT_DIR.mkdir(exist_ok=True)
        log_path = CKPT_DIR / 'loss_log.csv'
        write_header = not log_path.exists()
        loss_csv = open(log_path, 'a', newline='')
        loss_writer = csv.writer(loss_csv)
        if write_header:
            loss_writer.writerow(['epoch', 'stage', 'train_loss', 'val_loss'])
            loss_csv.flush()

    nan_streak = 0
    for epoch in range(start_epoch, n_epochs):
        if hasattr(train_dl.sampler, 'set_epoch'):
            train_dl.sampler.set_epoch(epoch)   # type: ignore[union-attr]
        ep_sum, ep_cnt, stage = 0.0, 0, 1

        for batch in train_dl:
            stage, horizon, noise = stage_for_step(
                trainer.global_step, curriculum, cfg)
            cfg.noise_std = noise
            recon, disc = trainer.step(batch, device,
                                       horizon_override=horizon)
            step = trainer.global_step

            if not math.isfinite(recon):
                nan_streak += 1
                if is_main():
                    print(f'  [WARN] step {step}: NaN loss (streak={nan_streak})')
                if nan_streak >= 10:
                    if is_main():
                        trainer.save(str(CKPT_DIR / f'train_EMERGENCY_step{step:06d}.pt'))
                        print('10 consecutive NaN steps — emergency save, stopping.')
                    sys.exit(1)
                continue
            nan_streak = 0
            ep_sum += recon
            ep_cnt += 1

            if is_main() and step % args.log_every == 0:
                print(f'epoch {epoch:3d}  step {step:6d}  stage {stage} | '
                      f'recon={recon:.4f}  disc={disc:.4f}  h={horizon}')

            if is_main() and args.ckpt_every > 0 and step > 0 \
                    and step % args.ckpt_every == 0:
                path = CKPT_DIR / f'train_step{step:06d}.pt'
                trainer.save(str(path))
                print(f'  [ckpt] {path.name}')

        train_loss = ep_sum / ep_cnt if ep_cnt else float('nan')
        val_loss = float('nan')
        if val_dl is not None and is_main():
            # score at the horizon this stage actually trains, not the full one
            _, val_horizon, _ = stage_for_step(trainer.global_step, curriculum, cfg)
            val_loss = trainer.validate(val_dl, device,
                                        horizon_override=val_horizon)

        if is_main():
            print(f'  [epoch {epoch:3d}] train={train_loss:.4f}  val={val_loss:.4f}')
            if loss_writer is not None and loss_csv is not None:
                loss_writer.writerow([epoch, stage, f'{train_loss:.6f}',
                                      f'{val_loss:.6f}'])
                loss_csv.flush()
            if (epoch + 1) % 2 == 0:
                trainer.save(str(CKPT_DIR / f'train_epoch{epoch:03d}.pt'))
        barrier(long=True)

    if is_main() and loss_csv is not None:
        loss_csv.close()
    cleanup()


if __name__ == '__main__':
    sys.stdout.reconfigure(line_buffering=True)   # type: ignore[union-attr]
    main()
