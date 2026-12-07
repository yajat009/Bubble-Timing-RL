#!/bin/bash
# Confirmation of Exp 6 with new seeds 3, 4, 5: pretrain the head, evaluate it with the tuned noise size, then train R3d on top.
#   sbatch -J e6c-s3 scripts/exp6_confirm.sbatch 3         (about 4.5 GPU-h; safe to submit again after a stop)
#SBATCH --job-name=exp6-confirm
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
S=$1; W=/pub/ynagaraj/bubble_posttrain; PY=/pub/ynagaraj/envs/bubble/bin/python
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
[ -f $W/head_pretrained_s$S.pt ] || { $PY scripts/pretrain_head_v2.py --twalls 90 94 98 102 106 110 --seed $S --out-file head_pretrained_s$S.tmp.pt; mv $W/head_pretrained_s$S.tmp.pt $W/head_pretrained_s$S.pt; }
F=$($PY -c "
import json, numpy as np
r = {int(k): v for k, v in json.load(open('results/diagnostics/heldout_residuals.json')).items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(','.join(f'{(1 / x) ** 0.75:.4f}' for x in ratio))")
O=results/posttrain/exp6/eval_confirm_tuned_s$S
[ -f $O/eval_seeds.json ] || $PY scripts/eval_seeds_v2.py --ckpt /pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt --twalls 97 107 \
    --seeds 0 1 2 3 --heads rescaledtuned_s$S=rescale:$F:$W/head_pretrained_s$S.pt --out $O
bash scripts/exp6_run.sbatch R3d $S
