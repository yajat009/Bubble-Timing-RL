#!/bin/bash
# The paid part of the fork plan, one stage at a time, on a machine with one GPU. Each stage stops by itself; the next one is started by hand after its gate is read.
#   sudo tar -xf fork_pack.tar -C / && sudo chown -R $USER /pub && cd /pub/ynagaraj/Bubble-Timing-RL
#   bash scripts/fork_lambda.sh setup        environment and a check that the model loads
#   bash scripts/fork_lambda.sh preflight    parents of seed 0, speed, does the gain change the fate? (gates: 2.0 frames/s for one pair, the batched speed training needs, and the action gate)
#   bash scripts/fork_lambda.sh train        parents and the 3 arms for the 6 seeds, seed by seed, so every finished seed is complete
#   bash scripts/fork_lambda.sh eval         locked evaluation: 4 arms x 6 seeds, no score printed
#   bash scripts/fork_lambda.sh score        once, at the end
# Safe to start a stage again: finished parts are skipped, and training continues after its last update. /pub/ynagaraj/fork_results.tar is renewed after every part.
set -euo pipefail
E=/pub/ynagaraj/envs/bubble; R=/pub/ynagaraj/fork_rl; FORKS=${FORKS:-4800}; BATCH=${BATCH:-8}; ACTION=${ACTION:-gain}      # the pivot of the plan: ACTION=noise bash scripts/fork_lambda.sh preflight
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4 PATH=$HOME/.local/bin:$PATH
[ $ACTION = noise ] && { mkdir -p ${R}_noise; for f in starts_train starts_eval reference_train reference_eval; do ln -sf $R/$f.npz ${R}_noise/; done; R=${R}_noise; }
run() { $E/bin/python scripts/fork_rl_v2.py "$@" --root $R --action $ACTION --batch $BATCH --forks $FORKS --scale $($E/bin/python scripts/tuned_factors.py); }
keep() { tar -cf /pub/ynagaraj/fork_results.tmp -C $R $(cd $R && ls -d runs eval preflight 2>/dev/null) && mv /pub/ynagaraj/fork_results.tmp /pub/ynagaraj/fork_results.tar; }
case $1 in
setup)
    command -v uv >/dev/null || pip install --user -q uv
    [ -f $E/READY ] || { uv venv --clear --python 3.11 $E && uv pip install --python $E/bin/python --index-strategy unsafe-best-match -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple && touch $E/READY; }
    $E/bin/python -c "
import torch; from bubbleformer_io import load_model
assert torch.cuda.is_available(); load_model('/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt', 'cuda'); print('CHECK OK', torch.cuda.get_device_name())"
    $E/bin/python scripts/test_output_scale.py; $E/bin/python scripts/test_lifecycle.py; $E/bin/python scripts/test_gain_policy.py;;
preflight) run farm --split train --seed 0; run preflight --seed 0; keep;;
train)
    grep -q '"action_gate": true' $R/preflight/report_s0.json && grep -q '"speed_gate": true' $R/preflight/report_s0.json || { echo "STOP: a preflight gate did not pass"; exit 1; }
    for S in 0 1 2 3 4 5; do run farm --split train --seed $S; for A in rl sham contextual; do [ -f $R/runs/${A}_s$S/policy.pt ] || run train --arm $A --seed $S; keep; done; done; echo "TRAINING FINISHED";;
eval) for S in 0 1 2 3 4 5; do run farm --split eval --seed $S; for A in rl sham contextual static; do run eval --arm $A --seed $S; keep; done; rm -rf $R/parents_eval_s$S; done; echo "EVALUATION FINISHED";;
score) $E/bin/python scripts/fork_score.py --root $R; cp results/fork_rl/score.md $R/eval/; keep;;
*) echo "stage?"; exit 1;;
esac
