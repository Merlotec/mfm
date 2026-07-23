"""
Episodic FVM dataset for MFM training (design §10, episodic sampling).

Each training example is an EPISODE:

    1. a system = one (mesh geometry, parameter draw ... ) group
    2. N ~ U{1..N_max} context trajectories from that system
    3. one query trajectory from that system, independent IC / segment
    4. c is encoded from the context; loss lands on the query only

Grouping: the fvm_gen layouts put runs under mesh_<uid>/run_XXXX_<uid>.  Runs
on the same mesh share geometry but have DIFFERENT parameter draws, so a
"system" here is a single run — and its context comes from disjoint temporal
segments of the same run (prefix/demonstration hybrid), never overlapping the
query's frames or future (design §3.6: never let the context contain the
query's future).  When a params.json is shared across several runs (an
explicit multi-IC sweep), those runs form one system and the context is drawn
from sibling runs — the pure demonstration regime.

Held-out split is by SYSTEM, not by trajectory: generalisation to unseen
parameter values is the claim being made (design §10).

Normalisation: NONE per-trajectory.  Frames are returned in physical units;
one fixed global standardisation (computed once over the training set) is
stored alongside for the loss/feature scaling only (design §3.5) — rescaling
per episode would erase exactly the amplitude signal c must infer.

Rendered frames come from the shared MeshRenderer (fvm_gen), cached per mesh.
"""

import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler

# ---- inject solver + generator paths so MeshRenderer is importable ----
_FLSIM_ROOT = Path(__file__).resolve().parents[2]           # .../flsim
for _p in (_FLSIM_ROOT / 'fvm_solver', _FLSIM_ROOT / 'fvm_model' / 'fvm_gen'):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from renderer import MeshRenderer  # noqa: E402


# ---------------------------------------------------------------------------
# Renderer / mask helpers (same conventions as hfm.data)
# ---------------------------------------------------------------------------

def build_renderer(mesh_dir: Path, resolution: tuple[int, int],
                   device: str = 'cpu') -> MeshRenderer:
    H, W = resolution
    cache = mesh_dir / f'renderer_cache_{H}x{W}.pt'
    mesh_pkl = mesh_dir / 'shared_mesh.pkl'
    if not mesh_pkl.exists():
        raise FileNotFoundError(f'shared_mesh.pkl not found in {mesh_dir}')
    with open(mesh_pkl, 'rb') as f:
        mesh_dict = pickle.load(f)
    fvm_mesh = mesh_dict['mesh']
    verts = fvm_mesh.vertices.cpu().numpy()
    n_cells = int(fvm_mesh.cells.shape[0])
    if cache.exists():
        r = MeshRenderer.from_cache(str(cache), device=device)
        if r._c2v_tri.max().item() + 1 == n_cells:
            return r
        cache.unlink()
    r = MeshRenderer(verts, fvm_mesh.cells.cpu().numpy(),
                     resolution=resolution, device=device)
    r.save_cache(str(cache))
    return r


def load_pixel_mask(mesh_dir: Path, renderer: MeshRenderer,
                    resolution: tuple[int, int]) -> torch.Tensor:
    """(1, 1, H, W) float mask — 1 inside the fluid mesh, 0 in obstacles."""
    H, W = resolution
    cache = mesh_dir / f'pixel_mask_{H}x{W}.pt'
    n_int = len(renderer._interior_idx)
    if cache.exists():
        m = torch.load(cache, weights_only=True)
        if m.shape == (1, 1, H, W) and int(m.sum()) == n_int:
            return m.float()
        cache.unlink()
    m = torch.zeros(H * W, dtype=torch.bool)
    m[renderer._interior_idx] = True
    m = m.view(1, 1, H, W)
    torch.save(m, cache)
    return m.float()


# ---------------------------------------------------------------------------
# Frame loading:  npz primitives -> conserved-variable pixel grid
# ---------------------------------------------------------------------------

def _frame_files(run_dir: Path) -> List[Path]:
    fs = [f for f in run_dir.iterdir()
          if f.name.startswith('t_') and f.name.endswith('.npz')]
    return sorted(fs, key=lambda f: float(f.stem[2:]))


def render_prim_frame(path: Path, renderer: MeshRenderer) -> torch.Tensor:
    """One t_*.npz -> [4, H, W] primitives (Vx, Vy, rho, T), physical units."""
    d = np.load(path)
    vals = d['cell_primatives'].astype(np.float32) * d['prim_std'] + d['prim_mean']
    return renderer.render_cell_smooth(vals)


def prims_grid_to_cons(w: torch.Tensor, C_v: float) -> torch.Tensor:
    """[T, 4, H, W] primitives -> conserved (rho vx, rho vy, rho, E)."""
    vx, vy, rho, T = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
    rho = rho.clamp_min(1e-6)
    T = T.clamp_min(1e-6)
    E = rho * (C_v * T + 0.5 * (vx ** 2 + vy ** 2))
    return torch.stack([rho * vx, rho * vy, rho, E], dim=1)


# ---------------------------------------------------------------------------
# Global normalisation stats (design §3.5)
# ---------------------------------------------------------------------------
# ONE fixed standardisation over the whole training set — never per trajectory,
# which would erase the amplitude signal c must infer.  Used only to scale the
# loss (the model itself works in physical units end to end).

def compute_global_stats(systems: List['SystemRecord'], resolution: int,
                         n_samples: int = 100,
                         seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean/std of the CONSERVED variables across systems."""
    rng = np.random.default_rng(seed)
    renderers: dict[Path, MeshRenderer] = {}
    s1 = torch.zeros(4)
    s2 = torch.zeros(4)
    cnt = 0
    all_frames = [(rec, f) for rec in systems
                  for run in rec.frames for f in run]
    idx = rng.permutation(len(all_frames))[:n_samples]
    for i in idx:
        rec, fpath = all_frames[int(i)]
        if rec.mesh_dir not in renderers:
            renderers[rec.mesh_dir] = build_renderer(
                rec.mesh_dir, (resolution, resolution))
        w = render_prim_frame(fpath, renderers[rec.mesh_dir]).unsqueeze(0)
        q = prims_grid_to_cons(w, float(rec.params.get('C_v', 2.0)))[0]
        fin = torch.isfinite(q).all(dim=0)
        q = q[:, fin]
        s1 += q.sum(dim=1)
        s2 += (q ** 2).sum(dim=1)
        cnt += q.shape[1]
    mean = s1 / max(cnt, 1)
    std = ((s2 / max(cnt, 1)) - mean ** 2).clamp_min(0).sqrt().clamp_min(1e-6)
    return mean, std


def load_or_compute_global_stats(root: Path, systems: List['SystemRecord'],
                                 resolution: int) -> tuple[torch.Tensor, torch.Tensor]:
    stats_path = root / 'mfm_input_stats.json'
    if stats_path.exists():
        with open(stats_path) as f:
            s = json.load(f)
        return torch.tensor(s['mean']), torch.tensor(s['std'])
    print('Computing global normalisation stats (once)...')
    mean, std = compute_global_stats(systems, resolution)
    with open(stats_path, 'w') as f:
        json.dump({'mean': mean.tolist(), 'std': std.tolist()}, f)
    print(f'  saved {stats_path}   std={std.tolist()}')
    return mean, std


# ---------------------------------------------------------------------------
# System discovery
# ---------------------------------------------------------------------------

@dataclass
class SystemRecord:
    """One system: a set of runs sharing (mesh, params).  Usually one run."""
    mesh_dir: Path
    run_dirs: List[Path]
    params: dict
    frames: List[List[Path]]      # per run, sorted frame files
    dt: float


def _discover_mesh_dirs(root: Path) -> List[Path]:
    if (root / 'shared_mesh.pkl').exists():
        return [root]
    out = [p for p in sorted(root.iterdir())
           if p.is_dir() and (p / 'shared_mesh.pkl').exists()]
    if not out:
        raise RuntimeError(f'No shared_mesh.pkl under {root}')
    return out


def discover_systems(root: Path, first_frame: int = 20,
                     min_frames: int = 12) -> List[SystemRecord]:
    """Group runs into systems.  Runs sharing identical params.json on one mesh
    are one system (multi-IC demonstration regime); otherwise each run is its
    own system and context comes from disjoint segments."""
    systems: List[SystemRecord] = []
    for mdir in _discover_mesh_dirs(root):
        by_params: dict[str, list[Path]] = {}
        for rdir in sorted(p for p in mdir.iterdir()
                           if p.is_dir() and p.name.startswith('run')):
            pj = rdir / 'params.json'
            params = json.load(open(pj)) if pj.exists() else {}
            key = json.dumps(params, sort_keys=True)
            by_params.setdefault(key, []).append(rdir)
        for key, rdirs in by_params.items():
            frames = []
            for rd in rdirs:
                fs = _frame_files(rd)[first_frame:]
                if len(fs) >= min_frames:
                    frames.append(fs)
            if not frames:
                continue
            ts = [float(f.stem[2:]) for f in frames[0][:2]]
            dt = (ts[1] - ts[0]) if len(ts) == 2 else 0.01
            systems.append(SystemRecord(
                mesh_dir=mdir, run_dirs=rdirs, params=json.loads(key),
                frames=frames, dt=dt))
    return systems


def split_systems(systems: List[SystemRecord], holdout_frac: float = 0.1,
                  seed: int = 0) -> tuple[list, list]:
    """Hold out whole systems — never trajectories of seen systems."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(systems))
    n_hold = max(1, int(len(systems) * holdout_frac)) if len(systems) > 1 else 0
    hold = set(idx[:n_hold].tolist())
    train = [s for i, s in enumerate(systems) if i not in hold]
    test = [s for i, s in enumerate(systems) if i in hold]
    return train, test


# ---------------------------------------------------------------------------
# Episode dataset
# ---------------------------------------------------------------------------

class EpisodeDataset(Dataset):
    """
    Yields dicts:
        context : [N, L, 4, H, W]   conserved variables, physical units
        history : [k, 4, H, W]      the frames feeding InitLatent (ends at q0)
        query   : [1 + horizon, 4, H, W]   q0 plus the rollout targets
        params  : [n_params]        ground-truth vector (probe / ablation 8)
        mask    : [1, H, W]
        dt      : float
        sys_idx : int
    N varies per episode (padded to n_ctx_max with a validity count) so the
    posterior is calibrated across context sizes.
    """

    def __init__(self, systems: List[SystemRecord], cfg, resolution: int = 256,
                 episodes_per_system: int = 8, seed: int = 0):
        from .model import params_to_vector      # local import, avoids cycle
        self._params_to_vector = params_to_vector
        self.systems = systems
        self.cfg = cfg
        self.res = resolution
        self.eps = episodes_per_system
        self.rng = np.random.default_rng(seed)
        self._renderers: dict[Path, MeshRenderer] = {}
        self._masks: dict[Path, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.systems) * self.eps

    def _renderer(self, mesh_dir: Path) -> MeshRenderer:
        if mesh_dir not in self._renderers:
            self._renderers[mesh_dir] = build_renderer(
                mesh_dir, (self.res, self.res))
            self._masks[mesh_dir] = load_pixel_mask(
                mesh_dir, self._renderers[mesh_dir], (self.res, self.res))
        return self._renderers[mesh_dir]

    def _load_span(self, files: List[Path], start: int, n: int,
                   renderer: MeshRenderer, C_v: float) -> torch.Tensor:
        w = torch.stack([render_prim_frame(files[start + i], renderer)
                         for i in range(n)])
        return prims_grid_to_cons(w, C_v)

    def __getitem__(self, idx: int):
        cfg = self.cfg
        sys_idx = idx // self.eps
        rec = self.systems[sys_idx]
        renderer = self._renderer(rec.mesh_dir)
        mask = self._masks[rec.mesh_dir]
        C_v = float(rec.params.get('C_v', 2.0))

        L = cfg.ctx_len
        k = cfg.h_history
        q_len = 1 + cfg.rollout_horizon
        n_ctx = int(self.rng.integers(1, cfg.n_ctx_max + 1))

        # ---- query span (history + targets) from one run ----
        # history = q^{-k+1..0} feeds InitLatent; its last frame IS q0, the
        # rollout input, so the span needs k + horizon frames in total.
        run_i = int(self.rng.integers(len(rec.frames)))
        qfiles = rec.frames[run_i]
        need_q = k + (q_len - 1)
        # With a single run the context comes from a segment strictly BEFORE
        # the query, so leave room for at least one context window up front.
        lo = L if len(rec.frames) == 1 else 0
        q_start = int(self.rng.integers(lo, max(lo + 1, len(qfiles) - need_q)))
        span = self._load_span(qfiles, q_start, need_q, renderer, C_v)
        history = span[:k]
        query = span[k - 1:]                    # [1 + horizon, ...], q0 first

        # ---- context trajectories ----
        ctx = []
        for _ in range(n_ctx):
            if len(rec.frames) > 1:
                # demonstration regime: a sibling run, independent IC
                cand = [j for j in range(len(rec.frames)) if j != run_i]
                cj = int(self.rng.choice(cand))
                cfiles = rec.frames[cj]
                c_start = int(self.rng.integers(0, max(1, len(cfiles) - L)))
            else:
                # single run: a segment disjoint from the query's span AND its
                # future — sample strictly before it (design §3.6)
                cfiles = qfiles
                hi = max(1, q_start - L)
                c_start = int(self.rng.integers(0, hi))
            ctx.append(self._load_span(cfiles, c_start, L, renderer, C_v))
        # pad to n_ctx_max for batchability; n_ctx marks validity
        while len(ctx) < cfg.n_ctx_max:
            ctx.append(torch.zeros_like(ctx[0]))
        context = torch.stack(ctx)                          # [N_max, L, 4, H, W]

        params_vec = self._params_to_vector(rec.params, 'cpu')
        return {
            'context': context, 'n_ctx': n_ctx, 'history': history,
            'query': query, 'params': params_vec, 'mask': mask[0],
            'dt': rec.dt, 'sys_idx': sys_idx,
        }


def collate_episodes(batch: list) -> dict:
    """Stack a batch of episodes.  dt must agree within a batch (it does for a
    single sweep); mixed-dt datasets should use batch_size grouping upstream."""
    out = {
        'context': torch.stack([b['context'] for b in batch]),
        'n_ctx': torch.tensor([b['n_ctx'] for b in batch]),
        'history': torch.stack([b['history'] for b in batch]),
        'query': torch.stack([b['query'] for b in batch]),
        'params': torch.stack([b['params'] for b in batch]),
        'mask': torch.stack([b['mask'] for b in batch]),
        'dt': float(batch[0]['dt']),
        'sys_idx': torch.tensor([b['sys_idx'] for b in batch]),
    }
    return out


class EpisodeDataModule:
    """Discovers systems, splits by system, exposes DataLoaders."""

    def __init__(self, data_dir: Path, cfg, batch_size: int = 2,
                 num_workers: int = 4, first_frame: int = 20,
                 holdout_frac: float = 0.1, episodes_per_system: int = 8,
                 resolution: int = 256, seed: int = 0):
        self.data_dir = Path(data_dir)
        self.cfg = cfg
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.first_frame = first_frame
        self.holdout_frac = holdout_frac
        self.eps = episodes_per_system
        self.res = resolution
        self.seed = seed
        self.train_set: Optional[EpisodeDataset] = None
        self.test_set: Optional[EpisodeDataset] = None
        # global (never per-trajectory) channel scale — loss weighting only
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None

    def setup(self):
        min_frames = (self.cfg.h_history + 1 + self.cfg.rollout_horizon
                      + self.cfg.ctx_len + 2)
        systems = discover_systems(self.data_dir, self.first_frame, min_frames)
        if not systems:
            raise RuntimeError(f'No usable systems under {self.data_dir}')
        train_sys, test_sys = split_systems(systems, self.holdout_frac, self.seed)
        self.mean, self.std = load_or_compute_global_stats(
            self.data_dir, train_sys, self.res)
        self.train_set = EpisodeDataset(train_sys, self.cfg, self.res,
                                        self.eps, self.seed)
        self.test_set = (EpisodeDataset(test_sys, self.cfg, self.res,
                                        self.eps, self.seed + 1)
                         if test_sys else None)
        print(f'Systems: {len(train_sys)} train / {len(test_sys)} held out '
              f'({len(self.train_set)} train episodes)')

    def train_dataloader(self) -> DataLoader:
        assert self.train_set is not None, 'call setup() first'
        sampler = None
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            sampler = DistributedSampler(self.train_set, shuffle=True,
                                         drop_last=True)
        return DataLoader(self.train_set, batch_size=self.batch_size,
                          shuffle=(sampler is None), sampler=sampler,
                          num_workers=self.num_workers,
                          collate_fn=collate_episodes, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def val_dataloader(self) -> Optional[DataLoader]:
        if self.test_set is None:
            return None
        return DataLoader(self.test_set, batch_size=self.batch_size,
                          shuffle=False, num_workers=self.num_workers,
                          collate_fn=collate_episodes, pin_memory=True,
                          persistent_workers=self.num_workers > 0)
