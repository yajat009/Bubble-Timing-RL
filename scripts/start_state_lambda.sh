#!/bin/bash
# Start-state test (step 2) on one Lambda A100. Same machine layout as scripts/fork_lambda.sh (fork_pack.tar unpacked to /pub/ynagaraj).
#   bash scripts/fork_lambda.sh setup          environment + model check (once)
#   bash scripts/start_state_lambda.sh data    Twall 97 and 107 at 512 x 512 from Hugging Face (about 4.2 GB each, resumable)
#   bash scripts/start_state_lambda.sh run     static forks from model and true states, head seeds 0-2 (SEEDS="0 1 2")
#   bash scripts/start_state_lambda.sh summary F(30) table -> /pub/ynagaraj/fork_rl/start_state/summary.json
# Results to copy back: /pub/ynagaraj/start_state_results.tar (renewed after every seed). Then TERMINATE the instance.
set -euo pipefail
E=/pub/ynagaraj/envs/bubble; R=/pub/ynagaraj/fork_rl; SEEDS=${SEEDS:-"0 1 2"}
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
keep() { tar -cf /pub/ynagaraj/start_state_results.tmp -C $R start_state && mv /pub/ynagaraj/start_state_results.tmp /pub/ynagaraj/start_state_results.tar; }
case $1 in
data) mkdir -p /pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D && $E/bin/python scripts/download_fullres_v2.py 97 107;;
run) for S in $SEEDS; do $E/bin/python scripts/start_state_v2.py run --seed $S --root $R --scale $($E/bin/python scripts/tuned_factors.py); keep; done; echo "RUN FINISHED";;
summary) $E/bin/python scripts/start_state_v2.py summary --root $R; keep;;
*) echo "stage?"; exit 1;;
esac
