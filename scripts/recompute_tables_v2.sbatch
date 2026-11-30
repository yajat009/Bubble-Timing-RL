#!/bin/bash
# Recompute the result tables with the fixed departure count (every event, also several in one frame).
# No new rollouts: every step reads rollout files that already exist and stops if one is missing.
# The GPU is not needed; the job uses the GPU partition only because the scripts load torch and the checkpoint.
#   sbatch scripts/recompute_tables_v2.sbatch
# Outputs overwrite the old tables in results/v2 and results/posttrain (git diff shows what changed).
#SBATCH --job-name=recompute
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=results/v2/logs/recompute_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT_S=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
CKPT_L=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-L-PB-Subcooled.ckpt
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
CMP="$PY scripts/compare_rollout_timing_v2.py --require-saved"

$PY scripts/departure_table_v2.py
# Section 6 and 8 of results/v2/RESULTS.md: S and L, Twall 97 and 107.
$CMP --ckpt $CKPT_S --twall 97  --neighbors 96 98
$CMP --ckpt $CKPT_L --twall 97  --neighbors 96 98   --tag _L
$CMP --ckpt $CKPT_L --twall 107 --neighbors 106 108 --tag _L
$CMP --ckpt $CKPT_S --twall 107 --neighbors 106 108 --tag _S
# Test D (rollouts from 4 more start frames). It reuses the saved rollouts.
$PY scripts/rollout_starts_v2.py --ckpt $CKPT_S --starts 250 500 750 995 --frames 1000
# results/posttrain/RESULTS.md, round 1: pretrained head, R2 and R3 (seed 0).
for TAG in _head _R2s0 _R3s0; do
    $CMP --ckpt $CKPT_S --twall 97  --neighbors 96 98   --tag $TAG --out results/posttrain
    $CMP --ckpt $CKPT_S --twall 107 --neighbors 106 108 --tag $TAG --out results/posttrain
done
echo "done; review with: git diff --stat results/"
