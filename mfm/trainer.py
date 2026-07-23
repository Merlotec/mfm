"""
Training loop for MFM (design §10).

One step processes a batch of episodes:

    c_g, c_s = encode_context(context)        # once, then frozen for the episode
    h        = init_hidden(history, c_g)
    unroll rollout_horizon steps from q0, feeding predictions forward
    loss     = MSE + spectral + KL + ||h||^2 (+ adversarial once active)

Curriculum stages (see hyperparams.json / scripts/train.py):
    1: horizon 1, teacher-forced, N = N_max     — sanity; c learns fast here
    2: horizon 2–4 pushforward                  — h starts mattering
    3: horizon 8–16, N ~ U, scheduled sampling  — h and c both earn their keep
    4: on-policy noise fine-tune                — off-manifold calibration

Teacher forcing is nearly free (ground truth squeezes straight into the canvas,
no encoder round trip) but leaves exposure bias — hence the pushforward stages.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .config import MFMConfig
from .model import MFM
from .discriminator import MFMDiscriminator
from .losses import FluidLoss, SpectralLoss, kl_divergence, latent_norm_penalty
from .distributed import allreduce_grads, allreduce_stats, host_grad_sync_enabled


class MFMTrainer:
    """Pairs MFM with the context-conditioned discriminator.

    GAN curriculum: reconstruction only until gan_start_step, then adv_weight
    ramps 0 -> cfg.disc_adv_weight over gan_ramp_steps.
    """

    def __init__(self, cfg: MFMConfig, lr: float = 2e-4,
                 weight_decay: float = 1e-5,
                 gan_start_step: int = 10_000, gan_ramp_steps: int = 2_000,
                 disc_update_threshold: float = 0.3,
                 cosine_t_max: int = 50_000, dx: float = 1.0,
                 channel_std: Optional[torch.Tensor] = None):
        self.cfg = cfg
        self.dx = dx
        # ONE fixed global per-channel scale (design §3.5) applied to the loss
        # only — the model itself stays in physical units.  Without it the
        # energy channel (O(100)) dominates the MSE and the loss magnitude
        # swings wildly across episodes.
        self.channel_std = (channel_std.view(1, 1, -1, 1, 1).float()
                            if channel_std is not None else None)
        self.model = MFM(cfg)
        self.discriminator = MFMDiscriminator(cfg)
        self.recon_crit = FluidLoss(cfg.l1_weight)
        self.spec_crit = SpectralLoss(cfg.spectral_high_k)

        self.gen_optimizer = optim.AdamW(self.model.parameters(), lr=lr,
                                         weight_decay=weight_decay)
        self.disc_optimizer = optim.Adam(self.discriminator.parameters(),
                                         lr=cfg.disc_lr, betas=(0.5, 0.999))
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.gen_optimizer, T_max=cosine_t_max)

        self.gan_start_step = gan_start_step
        self.gan_ramp_steps = gan_ramp_steps
        self.disc_update_threshold = disc_update_threshold
        self.global_step = 0

    # ------------------------------------------------------------------

    def _adv_weight(self) -> float:
        if self.global_step < self.gan_start_step:
            return 0.0
        ramp = min(1.0, (self.global_step - self.gan_start_step)
                   / max(1, self.gan_ramp_steps))
        return self.cfg.disc_adv_weight * ramp

    def to(self, device) -> 'MFMTrainer':
        self.model = self.model.to(device)
        self.discriminator = self.discriminator.to(device)
        self.recon_crit = self.recon_crit.to(device)
        self.spec_crit = self.spec_crit.to(device)
        return self

    def wrap_ddp(self, device) -> 'MFMTrainer':
        from .distributed import wrap_ddp as _wrap
        if host_grad_sync_enabled():
            return self
        self.model = _wrap(self.model, device, find_unused_parameters=True)
        self.discriminator = _wrap(self.discriminator, device,
                                   find_unused_parameters=True)
        return self

    def _unwrapped(self) -> MFM:
        return getattr(self.model, 'module', self.model)

    # ------------------------------------------------------------------

    def _forward_episode(self, batch: dict, device,
                         horizon_override: Optional[int] = None):
        """Roll the model over one batch of episodes.

        Returns (preds [B, T, 4, H, W], targets, aux dict).
        """
        cfg = self.cfg
        model = self._unwrapped()
        context = batch['context'].to(device)      # [B, N_max, L, 4, H, W]
        n_ctx = batch['n_ctx']
        history = batch['history'].to(device)
        query = batch['query'].to(device)
        mask = batch['mask'].to(device)                # [B, 1, H, W]
        params = batch['params'].to(device)
        dt = float(batch['dt'])

        # variable-length context: truncate to this batch's max valid N
        n_use = int(n_ctx.max().item())
        ctx_list = [context[:, i] for i in range(max(1, n_use))]

        c_g, c_s, mu, logvar = model.encode_context(
            ctx_list, dt, self.dx, mask=mask,
            given_params=params if cfg.context_mode == 'given' else None)
        h = model.init_hidden(history, c_g, self.dx)

        horizon = horizon_override or cfg.rollout_horizon
        horizon = min(horizon, query.shape[1] - 1)
        q = query[:, 0]
        if cfg.noise_std > 0 and model.training:
            q = q + torch.randn_like(q) * cfg.noise_std * q.std()

        preds = []
        for _ in range(horizon):
            q, h, _ = model.step(q, h, c_g, c_s, dt, self.dx, mask)
            preds.append(q)
        preds = torch.stack(preds, dim=1)
        targets = query[:, 1:1 + horizon]

        aux = {'c_g': c_g, 'mu': mu, 'logvar': logvar, 'h': h, 'mask': mask,
               'x_prev': query[:, 0]}
        return preds, targets, aux

    # ------------------------------------------------------------------

    def step(self, batch: dict, device,
             horizon_override: Optional[int] = None) -> Tuple[float, float]:
        """One optimisation step.  Returns (recon_loss, disc_loss)."""
        cfg = self.cfg
        self.model.train()
        self.discriminator.train()
        self.gen_optimizer.zero_grad()
        self.disc_optimizer.zero_grad()

        amp = device.type in ('cuda', 'xpu')
        adv_weight = self._adv_weight()

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=amp):
            preds, targets, aux = self._forward_episode(
                batch, device, horizon_override)

        preds_f, targets_f = preds.float(), targets.float()
        if self.channel_std is not None:
            scale = self.channel_std.to(device)
            preds_f, targets_f = preds_f / scale, targets_f / scale
        mask = aux['mask'].float()
        m = mask.unsqueeze(1)
        preds_m, targets_m = preds_f * m, targets_f * m

        recon = self.recon_crit(preds_m, targets_m)
        spec = torch.tensor(0.0, device=device)
        if cfg.spectral_weight > 0:
            spec = self.spec_crit(preds_m.flatten(0, 1), targets_m.flatten(0, 1))
        kl = torch.tensor(0.0, device=device)
        if aux['mu'] is not None:
            kl = kl_divergence(aux['mu'], aux['logvar'])
        h_reg = latent_norm_penalty(aux['h']).to(device)

        loss = (recon + cfg.spectral_weight * spec + cfg.kl_weight * kl
                + cfg.h_reg_weight * h_reg)

        # ---- discriminator (first predicted frame, matching hfm) ----
        d_loss_val = 0.0
        if adv_weight > 0:
            pred0 = preds_m[:, 0]
            real0 = targets_m[:, 0]
            x_prev = (aux['x_prev'] * mask).float()
            if self.channel_std is not None:      # same scale as pred0/real0
                x_prev = x_prev / self.channel_std.to(device)[:, 0]
            c_det = aux['c_g'].detach().float()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=amp):
                real_logit = self.discriminator(real0, x_prev, c_det)
                fake_logit = self.discriminator(pred0.detach(), x_prev, c_det)
            d_loss = (
                F.binary_cross_entropy_with_logits(
                    real_logit, torch.full_like(real_logit, 0.9))
                + F.binary_cross_entropy_with_logits(
                    fake_logit, torch.zeros_like(fake_logit)))
            d_loss_val = float(d_loss.item())

            finite = math.isfinite(d_loss_val)
            n, d_sum, bad = allreduce_stats(1.0, d_loss_val if finite else 0.0,
                                            0.0 if finite else 1.0)
            if bad > 0:
                self.gen_optimizer.zero_grad()
                self.disc_optimizer.zero_grad()
                return float('nan'), float('nan')
            d_gate = d_sum / n

            if self.disc_update_threshold < d_gate < 2.0:
                d_loss.backward()
                if host_grad_sync_enabled():
                    allreduce_grads([self.discriminator])
                nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1.0)
                self.disc_optimizer.step()
            self.disc_optimizer.zero_grad()

            if self.disc_update_threshold < d_gate < 2.0:
                for p in self.discriminator.parameters():
                    p.requires_grad_(False)
                with torch.autocast(device_type=device.type,
                                    dtype=torch.bfloat16, enabled=amp):
                    adv_logit = self.discriminator(pred0, x_prev,
                                                   aux['c_g'].float())
                loss = loss + adv_weight * F.binary_cross_entropy_with_logits(
                    adv_logit, torch.ones_like(adv_logit))

        # ---- global NaN bail (keeps DDP ranks in step) ----
        (bad,) = allreduce_stats(0.0 if torch.isfinite(loss) else 1.0)
        if bad > 0:
            self.gen_optimizer.zero_grad()
            for p in self.discriminator.parameters():
                p.requires_grad_(True)
            return float('nan'), d_loss_val

        loss.backward()
        if host_grad_sync_enabled():
            allreduce_grads([self.model])
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.gen_optimizer.step()
        self.scheduler.step()
        for p in self.discriminator.parameters():
            p.requires_grad_(True)

        self.global_step += 1
        return float(recon.item()), d_loss_val

    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self, dataloader, device,
                 horizon_override: Optional[int] = None) -> float:
        # Validate at the horizon the model has actually been trained to (the
        # current curriculum stage), not the full rollout_horizon.  Rolling a
        # 1-step-trained model out 8 steps just measures uncontrolled drift and
        # is the divergence that used to surface as an int(NaN) crash downstream.
        self.model.eval()
        total, count = 0.0, 0
        for batch in dataloader:
            preds, targets, aux = self._forward_episode(
                batch, device, horizon_override=horizon_override)
            preds, targets = preds.float(), targets.float()
            if self.channel_std is not None:
                scale = self.channel_std.to(device)
                preds, targets = preds / scale, targets / scale
            m = aux['mask'].float().unsqueeze(1)
            loss = self.recon_crit(preds * m, targets * m).item()
            if math.isfinite(loss):
                total += loss
                count += 1
        return total / count if count else float('nan')

    # ------------------------------------------------------------------

    def save(self, path: str):
        m = getattr(self.model, 'module', self.model)
        d = getattr(self.discriminator, 'module', self.discriminator)
        torch.save({
            'model': m.state_dict(),
            'discriminator': d.state_dict(),
            'gen_optimizer': self.gen_optimizer.state_dict(),
            'disc_optimizer': self.disc_optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'cfg': self.cfg,
            'global_step': self.global_step,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        self.model = getattr(self.model, 'module', self.model)
        self.discriminator = getattr(self.discriminator, 'module',
                                     self.discriminator)
        missing, unexpected = self.model.load_state_dict(ckpt['model'],
                                                         strict=False)
        if unexpected:
            print(f'  [warn] model unexpected keys: {unexpected}')
        if missing:
            print(f'  New/missing model keys (random init): {missing}')
        if 'discriminator' in ckpt:
            try:
                self.discriminator.load_state_dict(ckpt['discriminator'],
                                                   strict=False)
            except RuntimeError as e:
                print(f'  [warn] discriminator incompatible ({e}); reinit')
        for name, opt in (('gen_optimizer', self.gen_optimizer),
                          ('disc_optimizer', self.disc_optimizer)):
            if name in ckpt:
                try:
                    opt.load_state_dict(ckpt[name])
                except Exception:
                    print(f'  [warn] {name} reinitialised')
        if 'scheduler' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler'])
        self.global_step = ckpt.get('global_step', 0)
