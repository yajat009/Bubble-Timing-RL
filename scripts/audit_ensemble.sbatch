#!/bin/bash
# A1: the audit with ensembles. S or L alone, 8 rollouts with a tiny change of the start (1e-4 of each field's std), one Twall.
#   sbatch -J a1-L-97 scripts/audit_ensemble.sbatch L 97       (model S or L; Twall 85, 97, 107 or 117)
#SBATCH --job-name=audit
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
O=results/posttrain/audit/audit_$1_$2
[ -f $O/eval_seeds.json ] || /pub/ynagaraj/envs/bubble/bin/python scripts/eval_seeds_v2.py --ckpt /pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-$1-PB-Subcooled.ckpt \
    --twalls $2 --seeds 0 1 2 3 4 5 6 7 --perturb 1e-4 --heads ens$1=none --out $O
