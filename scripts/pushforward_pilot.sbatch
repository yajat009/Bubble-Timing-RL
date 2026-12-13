#!/bin/bash
# The pushforward pilot (Block 3P): array task 0 scores the public checkpoint S; 1-4 train and score A0 and A1 at training seeds 0 and 1. One free HPC3 A30 per task, no allocation charged.
# From the repo root: sbatch scripts/pushforward_pilot.sbatch. Safe to submit again: training continues from its last saved state, scoring from its last batch. STEPS=8000 is the one extension (a fresh run with its own schedule).
#SBATCH --job-name=pf-pilot
#SBATCH --array=0-4
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/pushforward/pilot_%A_%a.out
set -euo pipefail
E=/pub/ynagaraj/envs/bubble/bin/python; STEPS=${STEPS:-4000}; ROOT=/pub/ynagaraj/pushforward; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
ARM=(S A0 A0 A1 A1); SEED=(0 0 1 0 1); A=${ARM[$SLURM_ARRAY_TASK_ID]}; K=${SEED[$SLURM_ARRAY_TASK_ID]}; NAME=$A; [ $A = S ] || NAME=${A}_s$K; OUT=$ROOT/steps$STEPS/$NAME; mkdir -p $OUT
date; hostname; nvidia-smi -L; echo "$NAME, $STEPS steps"; W=(); ONE=S
if [ $A != S ]; then [ -f $OUT/weights.pt ] || $E scripts/pushforward_v2.py train --arm $A --seed $K --steps $STEPS --out $OUT; W=(--weights $OUT/weights.pt); ONE=$OUT/weights.pt; date; fi
$E scripts/pushforward_v2.py onestep --weights $ONE --starts $ROOT/starts_dev.npz --out $OUT/onestep.json
ln -sfn $ROOT/starts_dev.npz $OUT/starts_dev.npz
$E scripts/start_state_v2.py run --split dev --arm backbone --seed 0 --root $OUT --scale $($E scripts/tuned_factors.py) ${W[@]+"${W[@]}"}; date
echo TASK_DONE
