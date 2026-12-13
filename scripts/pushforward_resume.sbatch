#!/bin/bash
# Real kill-and-restart check before the pushforward pilot (Block 3P): 400 steps of A1 in one go, against the same run killed (SIGKILL) after its state at step 200 and continued by a new process. Free HPC3 GPU.
#SBATCH --job-name=pf-resume
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=/pub/ynagaraj/pushforward/resume_%j.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; ROOT=/pub/ynagaraj/pushforward/resume_$SLURM_JOB_ID; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
T="$E scripts/pushforward_v2.py train --arm A1 --seed 77 --steps 400"; date; hostname; nvidia-smi -L
$T --out $ROOT/full; date
$T --out $ROOT/cut & P=$!; until [ -f $ROOT/cut/state.pt ]; do sleep 1; done; sleep 20; kill -9 $P; wait $P || true; echo "killed after step 200"; $T --out $ROOT/cut; date
$E - $ROOT <<'PY'
import sys, torch
a, b = (torch.load(f"{sys.argv[1]}/{d}/weights.pt", map_location="cpu", weights_only=True)["model"] for d in ("full", "cut"))
worst = max(float((a[k].double() - b[k].double()).abs().max()) for k in a); print("RESUME largest weight difference", worst, "OK" if worst == 0 else "NOT IDENTICAL")
PY
rm -rf $ROOT; echo RESUME_DONE
