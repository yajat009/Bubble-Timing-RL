#!/bin/bash
# Experiment 5 extra baseline (no training): each pretrained head with its samples rescaled per field to the true
# one-step residual size. Tests whether the head's too-small noise alone explains much of the stall.
# Factors = 1 / (head sample RMS / true residual RMS), averaged over the head's TRAINING files 90, 98 and 106 in
# results/diagnostics/heldout_residuals.json, so the held-out files 97 and 107 are not used to set them.
#   sbatch scripts/exp5_rescaled.sbatch        (after exp5_pretrain.sbatch)
# Output: results/posttrain/exp5/eval_rescaled/eval_seeds.{md,json}, read with the other baselines.
#SBATCH --job-name=exp5-rescaled
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=results/posttrain/logs/exp5_rescaled_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
F=$($PY -c "
import json, numpy as np
r = json.load(open('results/diagnostics/heldout_residuals.json'))
r = {int(k): v for k, v in r.items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(','.join(f'{1 / x:.3f}' for x in ratio))")
echo "rescale factors (dfun, temperature, velx, vely): $F"
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 \
    --heads rescaled_s0=rescale:$F:$WORK/head_pretrained_s0.pt rescaled_s1=rescale:$F:$WORK/head_pretrained_s1.pt \
            rescaled_s2=rescale:$F:$WORK/head_pretrained_s2.pt \
    --out results/posttrain/exp5/eval_rescaled
