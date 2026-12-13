#!/bin/bash
# Block 2f (future_work/plans/EXPERIMENT_PLAN.md) on one Lambda A100: the frozen near-wall gate at Twall 97 and 107, head seeds 1-5. Run from the repo root on the instance, after
#   fork_pack.tar is unpacked to /pub/ynagaraj, scripts/fork_lambda.sh setup, scripts/start_state_lambda.sh data
#   bash scripts/gate_confirm_lambda.sh <gate row picked by Block 2e>
# The full head (noise) is rerun here: the GPU type changes the random numbers, and both arms must share them. Seeds run in pairs of arms, so a stopped run still leaves whole seeds.
# Results: /pub/ynagaraj/gate_confirm.tar (renewed after every arm). The last line of the log is DONE or RUN_FAILED: copy back and TERMINATE the instance either way.
set -uo pipefail
G=${1:?gate row}; E=/pub/ynagaraj/envs/bubble; ROOT=/pub/ynagaraj/gate_confirm; export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
main() {
    set -e; mkdir -p $ROOT; ln -sfn /pub/ynagaraj/fork_rl/starts_eval.npz $ROOT/starts_eval.npz; SCALE=$($E/bin/python scripts/tuned_factors.py); nvidia-smi -L; date
    for K in 1 2 3 4 5; do for A in "noise" "gate --gate-row $G"; do
        $E/bin/python scripts/start_state_v2.py run --arm $A --seed $K --root $ROOT --scale $SCALE; date
        tar -cf $ROOT.tmp -C $ROOT start_state && mv $ROOT.tmp $ROOT.tar
    done; done
}
( main ) && echo DONE || echo RUN_FAILED
