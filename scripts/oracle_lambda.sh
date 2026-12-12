#!/bin/bash
# Oracle tests T-A / T-B on one Lambda A100, same layout as scripts/start_state_lambda.sh (fork_pack.tar unpacked to /pub/ynagaraj; fork_lambda.sh setup done).
#   bash scripts/start_state_lambda.sh data   Twall 97 and 107 at 512 x 512 (needed by the catalog and the windows)
#   bash scripts/oracle_lambda.sh catalog     simulation departures (CPU, a few minutes)
#   bash scripts/oracle_lambda.sh run         head seeds 0-2 (SEEDS="0 1 2")
#   bash scripts/oracle_lambda.sh summary     -> /pub/ynagaraj/fork_rl/oracle/summary.json
# Copy back /pub/ynagaraj/oracle_results.tar, then TERMINATE the instance.
set -euo pipefail
E=/pub/ynagaraj/envs/bubble; R=/pub/ynagaraj/fork_rl; SEEDS=${SEEDS:-"0 1 2"}
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=4
keep() { tar -cf /pub/ynagaraj/oracle_results.tmp -C $R oracle && mv /pub/ynagaraj/oracle_results.tmp /pub/ynagaraj/oracle_results.tar; }
case $1 in
catalog) $E/bin/python scripts/oracle_v2.py catalog --root $R; keep;;
run) for S in $SEEDS; do $E/bin/python scripts/oracle_v2.py run --seed $S --root $R --scale $($E/bin/python scripts/tuned_factors.py); keep; done; echo "RUN FINISHED";;
summary) $E/bin/python scripts/oracle_v2.py summary --root $R; keep;;
*) echo "stage?"; exit 1;;
esac
