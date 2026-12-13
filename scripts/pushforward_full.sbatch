#!/bin/bash
# The full pushforward run (Block 3P): tasks 10-14 = A0, 20-24 = A1, training seed = last digit + 10. Training only; the final test is a separate job. One free HPC3 A30 per task, no allocation charged.
# From the repo root: sbatch scripts/pushforward_full.sbatch. Safe to submit again: continues from the last saved state.
#SBATCH --job-name=pf-full
#SBATCH --array=10-14,20-24
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/pushforward/full_%A_%a.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; T=$SLURM_ARRAY_TASK_ID; A=A$((T / 10 - 1)); K=$((T % 10 + 10)); OUT=/pub/ynagaraj/pushforward/full/${A}_s$K; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
date; hostname; nvidia-smi -L; echo "$A seed $K"; mkdir -p $OUT
[ -f $OUT/weights.pt ] || $E scripts/pushforward_v2.py train --arm $A --seed $K --steps 4000 --out $OUT
date; echo TASK_DONE
