#!/bin/bash
# The one final test of Block 3P: every trained model, without the head, at Twall 97 and 107 (the 229 pairs) and at the unseen 85 and 117 (starts_unseen.npz). One free HPC3 A30 per task, no allocation charged.
# Tasks as in pushforward_full.sbatch (10-14 A0, 20-24 A1); 0 = public checkpoint S at 85 / 117; 1-3 = full head (static arm), head seeds 1-3, at 85 / 117. Submit only tasks whose weights.pt exists.
#SBATCH --job-name=pf-final
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/pushforward/final_%A_%a.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; T=$SLURM_ARRAY_TASK_ID; P=/pub/ynagaraj/pushforward; SRC=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D; D=${TMPDIR:-/tmp}/final_$SLURM_JOB_ID; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
trap 'rm -rf "$D"' EXIT; trap 'exit 143' TERM; mkdir -p $D; date; hostname; nvidia-smi -L; SCALE=$($E scripts/tuned_factors.py)
if [ $T -ge 10 ]; then NAME=A$((T / 10 - 1))_s$((T % 10 + 10)); ARM=(--arm backbone --seed 0 --weights $P/full/$NAME/weights.pt); elif [ $T = 0 ]; then NAME=S; ARM=(--arm backbone --seed 0); else NAME=static; ARM=(--arm noise --seed $T); fi
OUT=$P/final/$NAME; mkdir -p $OUT; ln -sfn /pub/ynagaraj/fork_rl/starts_eval.npz $OUT/starts_eval.npz; ln -sfn $P/starts_unseen.npz $OUT/starts_unseen.npz; echo $NAME
$E scripts/start_state_v2.py run --split unseen "${ARM[@]}" --root $OUT --scale $SCALE; date
if [ $T -ge 10 ]; then
$E - $SRC $D <<'PY'
import sys, shutil, h5py, numpy as np
src, out = sys.argv[1:]
for t in (97, 107):                                  # as scripts/download_fullres_v2.py: 4 fields, float16
    shutil.copy(f"{src}/Twall_{t}.json", out); f = h5py.File(f"{src}/Twall_{t}.hdf5"); n, h, w = f["dfun"].shape
    a = np.lib.format.open_memmap(f"{out}/Twall_{t}_fields512.npy", mode="w+", dtype=np.float16, shape=(n, 4, h, w))
    for i in range(0, n, 100):
        for k, name in enumerate(("dfun", "temperature", "velx", "vely")): a[i:i + 100, k] = f[name][i:i + 100].astype(np.float16)
    a.flush()
PY
$E scripts/start_state_v2.py run --split eval "${ARM[@]}" --root $OUT --data $D --scale $SCALE; date
fi
echo TASK_DONE
