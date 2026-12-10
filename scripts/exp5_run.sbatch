#!/bin/bash
# Experiment 5, step 2: post-train one head with one reward, from the pretrained head of the same seed, and evaluate.
#   sbatch -J e5-R3d-s0 scripts/exp5_run.sbatch R3d 0          (reward, seed)
# Run all 9:  for R in R2 R3d R4; do for S in 0 1 2; do sbatch -J e5-$R-s$S scripts/exp5_run.sbatch $R $S; done; done
# Each run: <WORK>/runs/<reward>_exp5_s<seed>/, and results/posttrain/exp5/eval_<reward>_s<seed>/eval_seeds.{md,json}
# (4 evaluation rollouts at Twall 97 and 107, coarse statistics). Seed 0 also gets the full-resolution tables
# results/posttrain/exp5/rollout_timing_Twall_<T>_<reward>e5s0.md.
# Gate status: started Dec 6 before the Experiment 1 labels exist (see analysis/NEXT_RUNS.md). Results are provisional until then.
# Safe to submit again after a stop: training continues from runs/<name>/state.pt, and a finished run exits at once.
#SBATCH --job-name=exp5-run
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=results/posttrain/logs/exp5_%x_%j.out
set -euo pipefail
REWARD=$1; SEED=$2; NAME=${REWARD}_exp5_s${SEED}
# Reward rollouts of 200 bundles = 1,000 frames: Experiment 2 showed R3 only separates a 20% drop in departures from
# noise at >= 1,000 frames (500 frames: 1.95 < 2). Override with BUNDLES=100 for the old 500-frame setting.
BUNDLES=${BUNDLES:-200}
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
OUT=results/posttrain/exp5
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
mkdir -p $OUT
if [ -f $WORK/runs/$NAME/DONE ]; then echo "$NAME is already finished"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY scripts/posttrain_v2.py --legacy --ckpt $CKPT --reward $REWARD --seed $SEED --name $NAME \
    --pretrained $WORK/head_pretrained_s${SEED}.pt --bundles $BUNDLES
cp $WORK/runs/$NAME/log.jsonl $OUT/train_log_${NAME}.jsonl
$PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --heads ${REWARD}=$WORK/runs/$NAME/head.pt \
    --out $OUT/eval_${REWARD}_s${SEED}
if [ "$SEED" = 0 ]; then
    for T in 97 107; do
        [ $T = 97 ] && NB="96 98" || NB="106 108"
        $PY scripts/eval_posttrain_v2.py --ckpt $CKPT --head $WORK/runs/$NAME/head.pt --twall $T --tag _${REWARD}e5s0
        $PY scripts/compare_rollout_timing_v2.py --ckpt $CKPT --twall $T --neighbors $NB --tag _${REWARD}e5s0 \
            --out $OUT --require-saved
    done
fi
date > $WORK/runs/$NAME/DONE
