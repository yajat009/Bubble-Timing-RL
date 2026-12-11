#!/bin/bash
# Exp 8A, positive control: can the DiffusionNFT update of Exp 5-7 raise something easy? Same settings, 500-frame rollouts, seeds 0-2, no held-out evaluation.
#   sbatch -J e8a-vapor-s0 scripts/exp8a_run.sbatch vapor 0       arms: amplitude, noisy (amplitude with the reliability of the rising reward, 0.4), vapor, shuffled (about 1.5 GPU-h each)
#SBATCH --job-name=exp8a
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
ARM=$1; SEED=$2; NAME=easy_${ARM}_s${SEED}; W=/pub/ynagaraj/bubble_posttrain; PY=/pub/ynagaraj/envs/bubble/bin/python
case $ARM in amplitude|vapor) OPT="--easy $ARM";; noisy) OPT="--easy amplitude --easy-reliability 0.4";; shuffled) OPT="--easy vapor --shuffle-rewards";; *) exit 1;; esac
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
[ -f $W/runs/$NAME/DONE ] && exit 0
mkdir -p results/posttrain/exp8
$PY scripts/posttrain_v2.py --legacy --ckpt /pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt --reward Rise $OPT --seed $SEED --name $NAME \
    --pretrained $W/head_pretrained_s$SEED.pt --bundles 100 --output-scale $($PY scripts/tuned_factors.py)
cp $W/runs/$NAME/log.jsonl results/posttrain/exp8/train_log_$NAME.jsonl
date > $W/runs/$NAME/DONE
