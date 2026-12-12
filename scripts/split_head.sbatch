#!/bin/bash
# Split-head test (future_work/plans/EXPERIMENT_PLAN.md, Block 2c) on a free HPC3 GPU (no allocation charged). Submit from the repo root: sbatch scripts/split_head.sbatch
# Arms dfun and tv, head seed 0: oracle T-A / T-B events, then the start-state pairs, with the seeds of the existing arms; new files beside theirs. Fields go to the node's own disk. Safe to requeue: finished batches are kept.
#SBATCH --job-name=split-head
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/start_state_arms/split_job_%j.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; ROOT=/pub/ynagaraj/start_state_arms; D=${TMPDIR:-/tmp}/fields_$SLURM_JOB_ID; SRC=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
date; hostname; nvidia-smi -L; mkdir -p $D $ROOT; trap 'rm -rf "$D"' EXIT; df -h $D | tail -1
ln -sfn /pub/ynagaraj/fork_rl/starts_eval.npz $ROOT/starts_eval.npz
$E - $SRC $D <<'PY'
import sys, shutil, h5py, numpy as np
src, out = sys.argv[1:]
for t in (97, 107):                                  # as scripts/download_fullres_v2.py: 4 fields, float16
    shutil.copy(f"{src}/Twall_{t}.json", out); f = h5py.File(f"{src}/Twall_{t}.hdf5"); n, h, w = f["dfun"].shape
    a = np.lib.format.open_memmap(f"{out}/Twall_{t}_fields512.npy", mode="w+", dtype=np.float16, shape=(n, 4, h, w))
    for i in range(0, n, 100):
        for k, name in enumerate(("dfun", "temperature", "velx", "vely")): a[i:i + 100, k] = f[name][i:i + 100].astype(np.float16)
    a.flush(); print(t, a.shape, flush=True)
PY
date
for A in dfun tv; do $E scripts/oracle_v2.py run --arm $A --seed 0 --root /pub/ynagaraj/oracle_noise_off --data $D --scale $($E scripts/tuned_factors.py); date; done
for A in dfun tv; do $E scripts/start_state_v2.py run --arm $A --seed 0 --root $ROOT --data $D --scale $($E scripts/tuned_factors.py); date; done
echo ALL_ARMS_DONE
