#!/bin/bash
# Block 2e (future_work/plans/EXPERIMENT_PLAN.md): near-wall gate height on the six training Twall, one head seed per free HPC3 GPU (no allocation charged). From the repo root: sbatch scripts/gate_dev.sbatch
# Reads the 512 x 512 training files in place, writes only <ROOT>/start_state_train. Safe to submit again: finished batches are kept.
#SBATCH --job-name=gate-dev
#SBATCH --array=0-2
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/gate_dev/job_%A_%a.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; ROOT=/pub/ynagaraj/gate_dev; K=$SLURM_ARRAY_TASK_ID
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
date; hostname; nvidia-smi -L; [ -e $ROOT/starts_train.npz ]      # link to fork_rl/starts_train.npz, made before submitting
SCALE=$($E scripts/tuned_factors.py)
run() { $E scripts/start_state_v2.py run --split train --seed $K --root $ROOT --scale $SCALE "$@"; date; }
run --arm noise; run --arm tv; for G in 16 24 32 48; do run --arm gate --gate-row $G; done
echo ALL_ARMS_DONE
