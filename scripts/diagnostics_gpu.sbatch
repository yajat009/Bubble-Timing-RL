#!/bin/bash
# Short GPU checks: head noise size on held-out files, and Experiment 3 (departures in 50-frame rollouts).
#   sbatch scripts/diagnostics_gpu.sbatch
# About 1-2 GPU-hours. Outputs: results/diagnostics/heldout_residuals.md, short_horizon_events{,_head}.md
#SBATCH --job-name=diag-gpu
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/diagnostics/logs_diag_gpu_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY scripts/heldout_residuals_v2.py --ckpt $CKPT --head $WORK/head_pretrained.pt --twalls 90 98 106 97 107
$PY scripts/short_horizon_events_v2.py --ckpt $CKPT --twalls 97 107 --starts 40
$PY scripts/short_horizon_events_v2.py --ckpt $CKPT --twalls 97 107 --starts 40 --head $WORK/head_pretrained.pt --tag _head
