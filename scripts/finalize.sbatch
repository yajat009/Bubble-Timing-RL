#!/bin/bash
# Make every table from the results that exist now (CPU only; safe to run again): sbatch scripts/finalize.sbatch
#SBATCH --job-name=finalize
#SBATCH --account=ynagaraj
#SBATCH --partition=free
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=results/posttrain/logs/finalize_%j.out
set -uo pipefail          # no -e: one missing input must not stop the other tables
PY=/pub/ynagaraj/envs/bubble/bin/python
D=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=1
$PY scripts/summarize_exp5_v2.py
for T in 97 107; do
    [ $T = 97 ] && TAGS=("" _head) || TAGS=(_S _head)
    for R in R3d R4 R2; do [ -f $D/Twall_${T}_rollout_${R}e5s0_fields128.npy ] && TAGS+=(_${R}e5s0); done
    $PY scripts/rollout_diagnostics_v2.py --twall $T --tags "${TAGS[@]}" --out results/diagnostics/exp5
done
$PY scripts/rescore_rollouts_v2.py --workers 8
$PY scripts/reward_support_v2.py
$PY scripts/bubble_crossings_v2.py --workers 8
$PY scripts/exp7_verdict_v2.py --workers 8
