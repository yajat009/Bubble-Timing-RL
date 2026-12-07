#!/bin/bash
# Run the Exp 5 baselines again only to save their vapor masks (the first runs did not save them), so that
# rescore_rollouts_v2.py can score every method with both detectors.   sbatch scripts/exp5_resave.sbatch <base|rescaled>
#SBATCH --job-name=e5x-resave
#SBATCH --account=ynagaraj
#SBATCH --partition=free-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=results/posttrain/logs/%x_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
W=/pub/ynagaraj/bubble_posttrain
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
F=$(grep -h "rescale factors" results/posttrain/logs/exp5_rescaled_60244007.out | sed 's/.*: //')
if [ $1 = base ]; then LIST="S=none noise1=noise:1 noise05=noise:0.5 head_s0=$W/head_pretrained_s0.pt head_s1=$W/head_pretrained_s1.pt head_s2=$W/head_pretrained_s2.pt"
else LIST="rescaled_s0=rescale:$F:$W/head_pretrained_s0.pt rescaled_s1=rescale:$F:$W/head_pretrained_s1.pt rescaled_s2=rescale:$F:$W/head_pretrained_s2.pt"; fi
for H in $LIST; do N=${H%%=*}
    [ -f results/posttrain/resave/resave_$N/eval_seeds.json ] || $PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --heads $H --out results/posttrain/resave/resave_$N
done
