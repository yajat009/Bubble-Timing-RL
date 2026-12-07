#!/bin/bash
# Experiment 5 extra baseline: a supervised head that also knows about departures, but uses no reward and no rollouts.
# Same data, epochs and seeds as exp5_pretrain.sbatch; the loss near a departure counts 10 times (fixed, not tuned).
#   sbatch scripts/exp5_event.sbatch <seed>         (about 0.6 GPU-h)
#SBATCH --job-name=e5x-event
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
SEED=$1
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
[ -f results/posttrain/exp5/eval_event_s$SEED/eval_seeds.json ] && exit 0
[ -f $WORK/head_event_s$SEED.pt ] || $PY scripts/pretrain_head_v2.py --twalls 90 94 98 102 106 110 --seed $SEED --event-weight 10 --out-file head_event_s$SEED.pt
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --heads event_s$SEED=$WORK/head_event_s$SEED.pt \
    --out results/posttrain/exp5/eval_event_s$SEED
