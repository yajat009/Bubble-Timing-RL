#!/bin/bash
# Before the pushforward pilot (Block 3P): development starts, speed and memory in the worst case, and the stop-and-restart check. One free HPC3 GPU, no allocation charged.
#SBATCH --job-name=pf-check
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/pushforward/check_%j.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; ROOT=/pub/ynagaraj/pushforward; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
date; hostname; nvidia-smi -L
[ -f $ROOT/starts_dev.npz ] || $E scripts/pushforward_v2.py starts --out $ROOT
$E scripts/pushforward_v2.py onestep --weights S --starts $ROOT/starts_dev.npz --out $ROOT/check_onestep_S.json; date
$E scripts/pushforward_v2.py check --out $ROOT/check; date; rm -rf $ROOT/check
echo CHECK_DONE
