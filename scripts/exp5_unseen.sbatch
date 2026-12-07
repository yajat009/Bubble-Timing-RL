#!/bin/bash
# X6: do the Exp 5 methods still help outside the training range (Twall 85 and 117; training files are 90-110)?
# 3 training seeds per method, 2 evaluation rollouts each. Each finished method is skipped when submitted again.
#   sbatch scripts/exp5_unseen.sbatch        (about 2.5 GPU-h)
#SBATCH --job-name=e5x-unseen
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
W=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
F=$($PY -c "
import json, numpy as np
r = {int(k): v for k, v in json.load(open('results/diagnostics/heldout_residuals.json')).items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(','.join(f'{(1 / x) ** 0.75:.4f}' for x in ratio))")
for M in S head rescaledtuned R3d R4 event R2; do
    OUT=results/posttrain/unseen/unseen_$M
    [ -f $OUT/eval_seeds.json ] && continue
    H=""
    for S in 0 1 2; do case $M in
        S) H="S=none";;
        head) H="$H head_s$S=$W/head_pretrained_s$S.pt";;
        rescaledtuned) H="$H rescaledtuned_s$S=rescale:$F:$W/head_pretrained_s$S.pt";;
        event) H="$H event_s$S=$W/head_event_s$S.pt";;
        *) [ -f $W/runs/${M}_exp5_s$S/DONE ] && H="$H ${M}_s$S=$W/runs/${M}_exp5_s$S/head.pt";;
    esac; done
    [ -n "$H" ] && $PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 85 117 --seeds 0 1 --heads $H --out $OUT
done
