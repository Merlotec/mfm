#!/bin/bash -l
# Per-rank launcher for the Dawn job — invoked by `srun` from dawn_train.slurm.
# Any arguments are passed straight through to scripts/train.py.
#
# The oneAPI modules are loaded HERE, inside each task, NOT in the batch script.
# Ported from hfm/scripts/dawn_task.sh — every workaround below was paid for in
# failed jobs there; keep them unless the Dawn stack changes underneath us.

# ---- oneAPI runtime: PIP, not modules --------------------------------------
# There are two coherent ways to get the SYCL/UR/MKL/CCL runtime, and MIXING THEM
# IS WHAT BREAKS:
#   (A) all-pip     — the `torch ... --index-url .../whl/xpu` wheel bundles its own
#                     oneAPI runtime into the venv (libsycl.so.8, libur_loader, MKL).
#   (B) all-module  — module-provided oneAPI + a torch built against that version.
#
# We use (A).  Loading intel-oneapi-compilers puts Dawn's 2025.0.3 runtime AHEAD of
# the venv on LD_LIBRARY_PATH, so the wheel's newer libsycl.so.8 resolves against
# the module's older libur_loader.so.0 and import torch dies with:
#   ImportError: .../libur_loader.so.0: version `LIBUR_LOADER_0.11' not found
# So: load ONLY the base/driver module (level-zero comes from the system driver),
# and let the venv supply everything else.  Do not add intel-oneapi-{compilers,mkl,
# ccl} back unless you also switch to strategy (B) wholesale.
module purge
module load default-dawn                       # base env + GPU (level-zero) driver

# venv with the XPU build of torch (must be e.g. 2.8.0+xpu — NOT +cu128):
source "$HOME/rds/hpc-work/venvs/flsim-xpu/bin/activate"   # EDIT to your env

# Make the venv's bundled oneAPI runtime win over anything the base module adds.
export LD_LIBRARY_PATH="${VIRTUAL_ENV}/lib64:${VIRTUAL_ENV}/lib:${LD_LIBRARY_PATH:-}"

# ---- XPU / oneCCL configuration --------------------------------------------
export ZE_FLAT_DEVICE_HIERARCHY=FLAT           # expose each PVC tile as its own XPU
                                               # (2 tiles/card -> xpu:0..7 per node)
# NOTE: ZE_AFFINITY_MASK (one tile per rank) was tried and made things WORSE —
# host SIGSEGV in the DDP-wrap allgather, i.e. it crashed EARLIER than the
# unmasked layout.  Leave it unset: all ranks see all 8 tiles, each computes on
# xpu:<SLURM_LOCALID>, and collectives are host-staged (host grad sync below),
# which sidesteps the peer-mapping faults entirely.
export CCL_ZE_IPC_EXCHANGE=sockets             # robust IPC handle exchange on SLURM
export CCL_ATL_TRANSPORT=ofi                   # oneCCL over libfabric (srun launch)

# libfabric provider.  We deliberately do NOT load the oneAPI modules (see above),
# so FI_PROVIDER_PATH points at the PIP-BUNDLED providers in the venv, which ship
# little more than tcp/shm.  Multi-node allreduce over tcp falls over under load
# (fi_cq_readerr err 265 / RECV_REDUCE entry failed) — hence single-node in the
# batch script.  If you must go multi-node, point FI_PROVIDER_PATH at the SYSTEM
# libfabric (verbs/psm3 for Dawn's fabric) and set FI_PROVIDER accordingly —
# check `fi_info -l` on a compute node first.
# export FI_PROVIDER=tcp                       # explicit; slow but functional
# export FI_PROVIDER_PATH=/usr/lib64/libfabric # system providers, if available

# oneCCL spawns worker THREADS and pins them to cores.  If it pins to a core outside
# this rank's cgroup cpuset, pthread_create fails with EINVAL(22) and you get:
#   CCL_ERROR| base_thread.cpp:22 start: pthread_create returns 22
#   oneCCL: exec.cpp:122 start_workers: failed to start worker # 0
#
# Do NOT compute the core id from SLURM_LOCALID/CPUS_PER_TASK: Dawn does not hand out
# contiguous blocks.  A real rank's mask looks like
#   0,2,4,6,8,10,12,14,16,18,20,22          (even cores only — HT siblings)
# so arithmetic like localid*cpus+cpus-1 lands on an odd core that is NOT in the set.
# oneCCL's default ('auto') is just as wrong — it picks high cores like 95.
# Ask the kernel instead: pin the worker to the LAST core actually allowed here.
export CCL_WORKER_COUNT=1
_NCORES=$(python -c 'import os; print(len(os.sched_getaffinity(0)))')
_LASTCORE=$(python -c 'import os; print(sorted(os.sched_getaffinity(0))[-1])')
# oneCCL parses CCL_WORKER_AFFINITY as a NODE-WIDE list of length
# local_proc_count * CCL_WORKER_COUNT and gives local process i slot i.  A bare
# integer parses only when local_proc_count == 1; with 8 ranks/node it dies with
#   env.cpp:1363 env_2_worker_affinity: failed to parse worker affinity
# Each rank gets its own copy of this env (per-task shell) and only ever reads
# its own slot, so filling EVERY slot with our own last core keeps the list the
# right length while guaranteeing the slot we read is inside our cpuset.
_LOCALN="${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS:-1}}"
export CCL_WORKER_AFFINITY=$(python -c "print(','.join(['$_LASTCORE'] * $_LOCALN))")
# Compute runs on the XPU; the host cores mostly feed the DataLoader — and MFM's
# loader is HEAVIER per item than hfm's (each episode renders N_max context
# trajectories x ctx_len frames + history + query through the MeshRenderer), so
# the workers need the cores more than the main process does.  Cap OMP and keep
# the last core free for the CCL worker pinned above.
_OMP=$(( _NCORES > 1 ? _NCORES - 1 : 1 ))
export OMP_NUM_THREADS=$(( _OMP > 4 ? 4 : _OMP ))

# --- collectives: NO oneCCL AT ALL -------------------------------------------
# History from hfm (identical stack, identical driver), because every line was
# paid for in failed jobs:
#   * oneCCL ZE path, topo checks off  -> GPU PDE page fault, first allreduce
#   * topo checks on                   -> same GPU PDE page fault
#   * + ZE_AFFINITY_MASK               -> host SIGSEGV in the DDP-wrap allgather
#   * CCL_ZE_ENABLE=0                  -> "ze_data was not initialized": XCCL
#                                         cannot build a device communicator
#                                         without ZE, so oneCCL is unusable here.
# Bypass the layer entirely: gloo process group on the HOST + manual gradient
# averaging (mfm/distributed.py: allreduce_grads, called in MFMTrainer.step).
# Compute stays on the XPUs; only gradients cross rank boundaries, D2H -> gloo
# shm allreduce -> H2D (~84MB/step for the 20.9M-param MFM => tens of ms).
# The CCL_* variables above are now inert; kept for the day oneCCL works again.
export MFM_DDP_BACKEND=gloo
export MFM_HOST_GRAD_SYNC=1

# oneCCL bring-up diagnostics.  `failed to start worker # 0` is a generic message;
# this prints the actual reason.  Set CCL_LOG_LEVEL=warn once it works — info is
# hundreds of lines per rank.
export CCL_LOG_LEVEL="${CCL_LOG_LEVEL:-warn}"

# Backend override: torch>=2.7 with an XPU build ships a NATIVE 'xccl' backend that
# does not go through oneccl_bindings_for_pytorch at all.  If Dawn's driver gets
# fixed, try device collectives again with:
# export MFM_DDP_BACKEND=xccl
# unset MFM_HOST_GRAD_SYNC

# ---- fail fast, with the reason, instead of silently training on CPU --------
# rank 0 prints what torch can actually see; init_distributed() hard-errors if a
# multi-rank job resolves to CPU (override: MFM_ALLOW_CPU=1).
if [ "${SLURM_PROCID:-0}" = "0" ]; then
  echo "=== rank0 env ==="
  echo "  nodes=${SLURM_NNODES:-?} ntasks=${SLURM_NTASKS:-?} localid=${SLURM_LOCALID:-?} cpus/task=${SLURM_CPUS_PER_TASK:-?}"
  echo "  OMP_NUM_THREADS=$OMP_NUM_THREADS CCL_WORKER_COUNT=$CCL_WORKER_COUNT CCL_WORKER_AFFINITY=$CCL_WORKER_AFFINITY"
  echo "  CCL_ATL_TRANSPORT=$CCL_ATL_TRANSPORT MFM_DDP_BACKEND=${MFM_DDP_BACKEND:-<auto>} MFM_HOST_GRAD_SYNC=${MFM_HOST_GRAD_SYNC:-0}"
  echo "  cpus visible to this rank: $(nproc) | affinity: $(taskset -pc $$ 2>/dev/null || echo n/a)"
  echo "  train.py args: $*"
  python - <<'PY' || true
import torch, torch.distributed as d
print('  torch', torch.__version__,
      '| xpu', torch.xpu.is_available() if hasattr(torch, 'xpu') else 'ABSENT',
      '| count', torch.xpu.device_count() if hasattr(torch, 'xpu') else 0)
for b in ('xccl', 'ccl', 'mpi', 'gloo'):
    fn = getattr(d, f'is_{b}_available', None)
    print(f'   backend {b:5s}: ', fn() if fn else 'no probe')
PY
  echo "================="
fi

# NOTE: no Lightning on Dawn.  Lightning's accelerator registry is {cpu, cuda,
# mps, tpu} — there is no XPU accelerator — so accelerator='auto' silently falls
# back to CPU on a PVC node.  scripts/train.py uses raw torch DDP via
# mfm/distributed.py, which selects xpu:<SLURM_LOCALID> and reads rank/size from
# the SLURM_* vars.
cd "$SLURM_SUBMIT_DIR"
exec python scripts/train.py "$@"
