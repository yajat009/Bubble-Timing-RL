#!/bin/bash
# Experiment 5, step 3: the baselines with no reward training, evaluated exactly like the post-trained heads.
#   sbatch scripts/exp5_baselines.sbatch        (after exp5_pretrain.sbatch)
# S alone (1 rollout, not random), the 3 pretrained heads, and Gaussian noise of the true residual size
# (sigma 1) and half of it (sigma 0.5). Output: results/posttrain/exp5/eval_baselines/eval_seeds.{md,json}
#SBATCH --job-name=exp5-base
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=results/posttrain/logs/exp5_baselines_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 \
    --heads S=none head_s0=$WORK/head_pretrained_s0.pt head_s1=$WORK/head_pretrained_s1.pt \
            head_s2=$WORK/head_pretrained_s2.pt noise1=noise:1.0 noise05=noise:0.5 \
    --out results/posttrain/exp5/eval_baselines
