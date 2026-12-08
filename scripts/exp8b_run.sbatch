#!/bin/bash
# Exp 8B: search 4 numbers with the rising reward (scale_search_v2.py), then evaluate like every other method (plus 2 rollouts at 85 and 117).
#   sbatch -J e8b-search-s0 scripts/exp8b_run.sbatch search 0       arms: search, search_shuffled (about 4.5 GPU-h each), grid (about 1.5); seeds 0-5
#SBATCH --job-name=exp8b
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
ARM=$1; SEED=$2; NAME=${ARM}_s${SEED}; W=/pub/ynagaraj/bubble_posttrain; PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt; OUT=results/posttrain/exp8
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
[ -f $W/runs/$NAME/DONE ] && exit 0
mkdir -p $OUT; SH=""; case $ARM in search) ;; search_shuffled) SH="--shuffle";; grid) SH="--grid";; *) exit 1;; esac
[ -f $W/runs/$NAME/policy.json ] || $PY scripts/scale_search_v2.py --ckpt $CKPT --seed $SEED --start $($PY scripts/tuned_factors.py) $SH
cp $W/runs/$NAME/log.jsonl $OUT/search_log_$NAME.jsonl; cp $W/runs/$NAME/policy.json $OUT/policy_$NAME.json
for T in 97 107 85 117; do
    [ $T = 97 ] || [ $T = 107 ] && { SEEDS="0 1 2 3"; E=eval_$NAME; } || { SEEDS="0 1"; E=unseen_$NAME; }
    [ -f $OUT/T$T/$E/eval_seeds.json ] && continue
    F=$($PY -c "import json; print(','.join(f'{x:.4f}' for x in json.load(open('$W/runs/$NAME/policy.json'))['factors']['$T']))")
    $PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls $T --seeds $SEEDS --heads $NAME=rescale:$F:$W/head_pretrained_s$SEED.pt --out $OUT/T$T/$E
done
date > $W/runs/$NAME/DONE
