#!/bin/bash
# Experiment 6 (exploratory, added Dec 7): does a reward add anything once the size of the head's noise is corrected?
# The same as exp5_run.sbatch, but every sample of the head is multiplied by the tuned factors of
# exp5_tuned_rescale.sbatch (alpha 0.75, chosen on training files), during the reward training and the evaluation.
# Compare with "rescaledtuned" (the same heads and factors, no reward). Rewards and settings are those of Exp 5.
#   sbatch -J e6-R3d-s0 scripts/exp6_run.sbatch R3d 0       (reward, seed; safe to submit again after a stop)
#SBATCH --job-name=exp6-run
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/posttrain/logs/exp6_%x_%j.out
set -euo pipefail
REWARD=$1; SEED=$2; NAME=${REWARD}_exp6_s${SEED}; ALPHA=0.75
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
OUT=results/posttrain/exp6
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
mkdir -p $OUT
[ -f $WORK/runs/$NAME/DONE ] && { echo "$NAME is already finished"; exit 0; }
F=$($PY -c "
import json, numpy as np
r = {int(k): v for k, v in json.load(open('results/diagnostics/heldout_residuals.json')).items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(' '.join(f'{(1 / x) ** $ALPHA:.4f}' for x in ratio))")
echo "factors $F"
$PY scripts/posttrain_v2.py --legacy --ckpt $CKPT --reward $REWARD --seed $SEED --name $NAME \
    --pretrained $WORK/head_pretrained_s${SEED}.pt --bundles 200 --output-scale $F
cp $WORK/runs/$NAME/log.jsonl $OUT/train_log_${NAME}.jsonl
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --heads tuned+${REWARD}=$WORK/runs/$NAME/head.pt \
    --out $OUT/eval_tuned_${REWARD}_s${SEED}
date > $WORK/runs/$NAME/DONE
