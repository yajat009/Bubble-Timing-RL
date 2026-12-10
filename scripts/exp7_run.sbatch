#!/bin/bash
# Experiment 7: why does the reward training fail? All arms start from the tuned noise size (like Exp 6), seeds 0-2.
#   shuffled - R3d, but each rollout gets the reward of a random rollout of its group. Control: any change here is not learned from the reward.
#   rise     - reward = rising-bubble rate (no departure detector), one weight per rollout, no cap.
#   riselocal- the same count, but each kept step is weighted by the count in the next 100 frames (--local-credit).
#   sbatch -J e7-rise-s0 scripts/exp7_run.sbatch rise 0       (arm, seed; safe to submit again after a stop)
#SBATCH --job-name=exp7-run
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
ARM=$1; SEED=$2; NAME=${ARM}_exp7_s${SEED}; OUT=results/posttrain/exp7
case $ARM in
    shuffled) OPT="--reward R3d --shuffle-rewards";;
    rise) OPT="--reward Rise --term-cap 1000";;
    riselocal) OPT="--reward Rise --term-cap 1000 --local-credit 100";;
    *) echo "unknown arm $ARM"; exit 1;;
esac
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
mkdir -p $OUT
[ -f $WORK/runs/$NAME/DONE ] && { echo "$NAME is already finished"; exit 0; }
F=$($PY -c "
import json, numpy as np
r = {int(k): v for k, v in json.load(open('results/diagnostics/heldout_residuals.json')).items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(' '.join(f'{(1 / x) ** 0.75:.4f}' for x in ratio))")
$PY scripts/posttrain_v2.py --legacy --ckpt $CKPT $OPT --seed $SEED --name $NAME --pretrained $WORK/head_pretrained_s${SEED}.pt --bundles 200 --output-scale $F
cp $WORK/runs/$NAME/log.jsonl $OUT/train_log_${NAME}.jsonl
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --heads tuned+$ARM=$WORK/runs/$NAME/head.pt --out $OUT/eval_tuned_${ARM}_s${SEED}
date > $WORK/runs/$NAME/DONE
