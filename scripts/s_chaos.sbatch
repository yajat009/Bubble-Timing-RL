#!/bin/bash
# X8: the backbone alone (S) has no noise, but two runs on different GPU types gave 1.53 and 2.96 departures per 100 frames at
# Twall 97, and 7.44 and 4.64 at 107. Is S chaotic, so that one rollout is not enough? 8 rollouts whose start frames
# differ by a tiny amount (1e-4 of each field's std), on one GPU type.   sbatch --gres=gpu:V100:1 scripts/s_chaos.sbatch V100   (or A30)
#SBATCH --job-name=e5x-chaos
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
nvidia-smi --query-gpu=name --format=csv,noheader
[ -f results/posttrain/resave/resave_Schaos$1/eval_seeds.json ] || /pub/ynagaraj/envs/bubble/bin/python scripts/eval_seeds_v2.py --ckpt /pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt \
    --twalls 97 107 --seeds 0 1 2 3 4 5 6 7 --perturb 1e-4 --heads Schaos$1=none --out results/posttrain/resave/resave_Schaos$1
