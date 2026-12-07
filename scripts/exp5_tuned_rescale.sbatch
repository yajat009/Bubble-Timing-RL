#!/bin/bash
# Experiment 5 extra baseline (no reward, no training): how much of the gain does ONE tuned number give?
# The full rescaling (exp5_rescaled.sbatch) overshoots the departure rate. Here the per-field factors are raised to a power
# alpha: 0 = the pretrained head, 1 = the full rescaling. alpha is chosen on TRAINING files only (94, 102, 110):
#   smallest mean over files and heads of |rate - simulation rate| / simulation rate + waiting-time W1 / (100 / simulation rate).
# Then the chosen alpha is tested once on the held-out files 97 and 107, like every other Exp 5 method.
#   sbatch scripts/exp5_tuned_rescale.sbatch        (about 2 GPU-h; each finished part is skipped when submitted again)
#SBATCH --job-name=e5x-tuned
#SBATCH --account=eecs195221_class_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/posttrain/logs/exp5_tuned_rescale_%j.out
set -euo pipefail
PY=/pub/ynagaraj/envs/bubble/bin/python
CKPT=/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt
WORK=/pub/ynagaraj/bubble_posttrain
OUT=results/posttrain/exp5
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts
factors() { $PY -c "
import json, numpy as np
r = {int(k): v for k, v in json.load(open('results/diagnostics/heldout_residuals.json')).items()}
ratio = np.mean([np.array(r[t]['head_rms']) / np.array(r[t]['true_rms']) for t in (90, 98, 106)], axis=0)
print(','.join(f'{(1 / x) ** $1:.4f}' for x in ratio))"; }
for A in 0 0.25 0.5 0.75 1; do
    D=$OUT/tune_rescale/alpha_$A
    [ -f $D/eval_seeds.json ] && continue
    F=$(factors $A)
    $PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 94 102 110 --seeds 0 --out $D \
        --heads h_s0=rescale:$F:$WORK/head_pretrained_s0.pt h_s1=rescale:$F:$WORK/head_pretrained_s1.pt h_s2=rescale:$F:$WORK/head_pretrained_s2.pt
done
BEST=$($PY - <<'P'
import glob, json, numpy as np
scores, lines = {}, ["# Choice of alpha on the training files 94, 102, 110", "", "| alpha | rate / simulation rate | score (lower is better) |", "|---|---|---|"]
for path in sorted(glob.glob("results/posttrain/exp5/tune_rescale/alpha_*/eval_seeds.json")):
    data, alpha = json.load(open(path)), path.split("alpha_")[1].split("/")[0]
    score, ratio = [], []
    for key, rows in data.items():
        twall, name = key.split("/")
        if name == "simulation_rate": continue
        sim = data[f"{twall}/simulation_rate"]
        for r in rows:
            score.append(abs(r["departure_rate"] - sim) / sim + r["waiting_times"] * sim / 100); ratio.append(r["departure_rate"] / sim)
    scores[alpha] = np.mean(score); lines.append(f"| {alpha} | {np.mean(ratio):.2f} | {np.mean(score):.3f} |")
best = min(scores, key=scores.get)
open("results/posttrain/exp5/tune_rescale/choice.md", "w").write("\n".join(lines + ["", f"Chosen: alpha = {best}"]) + "\n")
print(best)
P
)
F=$(factors $BEST); echo "chosen alpha $BEST, factors $F"
[ -f $OUT/eval_rescaledtuned/eval_seeds.json ] || $PY scripts/eval_seeds_v2.py --ckpt $CKPT --twalls 97 107 --seeds 0 1 2 3 --out $OUT/eval_rescaledtuned \
    --heads rescaledtuned_s0=rescale:$F:$WORK/head_pretrained_s0.pt rescaledtuned_s1=rescale:$F:$WORK/head_pretrained_s1.pt rescaledtuned_s2=rescale:$F:$WORK/head_pretrained_s2.pt
