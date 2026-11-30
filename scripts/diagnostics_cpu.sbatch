#!/bin/bash
# CPU-only checks on files that already exist (no new rollouts): R3 wall diagnostics and Table 8 comparison,
# Experiment 2 (reward sanity), and the Experiment 1 labeling clips.
#   sbatch scripts/diagnostics_cpu.sbatch
# The GPU is not used; the job uses the GPU partition only to match the other jobs. Outputs: results/diagnostics/,
# results/exp1_labels/ (copy that folder to your Mac to label it).
#SBATCH --job-name=diag-cpu
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=results/diagnostics/logs_diag_cpu_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
$PY scripts/rollout_diagnostics_v2.py --twall 97  --tags "" _L _head _R2s0 _R3s0
$PY scripts/rollout_diagnostics_v2.py --twall 107 --tags _S _L _head _R2s0 _R3s0
$PY scripts/reward_sanity_v2.py --twalls 98 106
$PY scripts/make_label_clips_v2.py --rollouts 97: 97:_head 97:_R3s0 107:_S 107:_head 107:_R3s0
