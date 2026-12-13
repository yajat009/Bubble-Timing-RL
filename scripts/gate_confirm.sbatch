#!/bin/bash
# Block 2f (future_work/plans/EXPERIMENT_PLAN.md): the frozen near-wall gate (row 16, picked on training Twall by Block 2e) at Twall 97 and 107, head seeds 1-5, one free HPC3 GPU per seed (no allocation charged).
# From the repo root: sbatch scripts/gate_confirm.sbatch. Same starts and noise as the A30 noise and tv runs in tv_seeds; output raw_gate16_s<seed>.pt there. Safe to submit again: finished batches are kept.
#SBATCH --job-name=gate-confirm
#SBATCH --array=1-5
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/tv_seeds/gate_%A_%a.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; ROOT=/pub/ynagaraj/tv_seeds; D=${TMPDIR:-/tmp}/fields_$SLURM_JOB_ID; SRC=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
for d in ${TMPDIR:-/tmp}/fields_*; do [ -O "$d" ] && [ -z "$(squeue -h -j ${d##*_} -o %T 2>/dev/null)" ] && echo "removing leftover $d" && rm -rf "$d"; done || true      # own fields of a preempted job
date; hostname; nvidia-smi -L; mkdir -p $D $ROOT; trap 'rm -rf "$D"' EXIT; trap 'exit 143' TERM; df -h $D | tail -1
[ -e $ROOT/starts_eval.npz ]      # link to fork_rl/starts_eval.npz, made before submitting (array jobs would race)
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
for A in gate; do $E scripts/start_state_v2.py run --arm $A --gate-row 16 --seed $SLURM_ARRAY_TASK_ID --root $ROOT --data $D --scale $($E scripts/tuned_factors.py); date; done
echo ALL_ARMS_DONE
