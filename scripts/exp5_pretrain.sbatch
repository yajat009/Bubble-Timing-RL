#!/bin/bash
# Experiment 5, step 1: pretrain 3 independent heads (seeds 0, 1, 2), so each training seed of the comparison
# starts from its own head. The training spread then includes pretraining randomness, not only RL randomness.
#   sbatch --array=0-2 scripts/exp5_pretrain.sbatch
# Needs the head data from posttrain_prepare.sbatch (already made). Saves <WORK>/head_pretrained_s<seed>.pt.
# Seed 0 uses the same seeds as the earlier head_pretrained.pt, so it should reproduce it up to GPU rounding.
#SBATCH --job-name=exp5-pre
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/posttrain/logs/exp5_pretrain_%a_%j.out
set -euo pipefail
SEED=${SLURM_ARRAY_TASK_ID:-0}
PY=/pub/ynagaraj/envs/bubble/bin/python
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
$PY scripts/pretrain_head_v2.py --twalls 90 94 98 102 106 110 --seed $SEED --out-file head_pretrained_s${SEED}.pt
