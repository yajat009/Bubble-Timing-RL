#!/bin/bash
# Checks raised by the Dec 1 peer review that need no labels and no reward training:
#   1. Table 8 audit: RVV against the start frame (0-1000), 200-frame rollouts, S and L, Twall 97 and 107.
#   2. Unseen-temperature audit at Twall 85 and 117, the only FC-72 subcooled files Bubbleformer never used
#      (97 is its validation file; 87, 91, 103, 111 and 115 do not exist in BubbleML 2.0). Both lie outside the
#      training range 86-116, so this is extrapolation. Neighbors for the noise floor: 86/88 and 114/116.
# Needs Twall 85 and 117 downloaded first (python scripts/download_bubbleml_v2.py 85 117, on a login or CPU node).
#   sbatch scripts/review_checks.sbatch          (all steps)
#   sbatch scripts/review_checks.sbatch rvv      (step 1 only)
#   sbatch scripts/review_checks.sbatch unseen   (step 2 only)
#SBATCH --job-name=review-checks
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=results/diagnostics/logs_review_checks_%j.out
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT_L=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-L-PB-Subcooled.ckpt
CKPT_S=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
mkdir -p results/diagnostics results/v2/logs
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { local name=$1; shift; echo "=== $name: start $(date +%T)"; "$@" > "results/v2/logs/$name.log" 2>&1; echo "=== $name: exit code $?, end $(date +%T)"; }
PART=${1:-all}
if [ "$PART" != unseen ]; then
    run rvv_sweep $PY scripts/rvv_start_sweep_v2.py --ckpt S=$CKPT_S L=$CKPT_L --twalls 97 107 \
        --starts 0 10 25 50 100 300 1000 --frames 200
fi
if [ "$PART" != rvv ]; then
    run S_rollout_85  $PY scripts/compare_rollout_timing_v2.py --ckpt $CKPT_S --twall 85  --neighbors 86 88   --tag _S
    run S_rollout_117 $PY scripts/compare_rollout_timing_v2.py --ckpt $CKPT_S --twall 117 --neighbors 114 116 --tag _S
fi
