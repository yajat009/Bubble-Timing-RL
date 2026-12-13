#!/bin/bash
# One seed pair (A0 and A1) of the full pushforward run on one Lambda A100, from the repo root on the instance, after pf_pack.tar (checkpoint and Bubbleformer code) is unpacked to /pub/ynagaraj:
#   bash scripts/pushforward_lambda.sh <training seed>      environment, training data (Twall 90, 98, 106 from Hugging Face), both trainings. Results: /pub/ynagaraj/pf_results.tar. The log ends with DONE or RUN_FAILED: copy back and TERMINATE either way.
set -uo pipefail
K=${1:?training seed}; export PATH=$HOME/.local/bin:$PATH PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts OMP_NUM_THREADS=8; E=/pub/ynagaraj/envs/bubble; D=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D; O=/pub/ynagaraj/pf_full
main() {
    set -e; mkdir -p $D $O; command -v uv >/dev/null || pip install --user -q uv
    uv venv -q --clear --python 3.11 $E; uv pip install -q --python $E/bin/python --index-strategy unsafe-best-match -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
    for t in 90 98 106; do curl -fsSL --retry 5 -o $D/Twall_$t.json https://huggingface.co/datasets/hpcforge/BubbleML_2/resolve/main/PoolBoiling-Subcooled-FC72-2D/Twall_$t.json; done
    pids=(); for t in 90 98 106; do $E/bin/python scripts/download_fullres_v2.py $t & pids+=($!); done; for p in "${pids[@]}"; do wait $p; done; nvidia-smi -L; date
    for A in A0 A1; do $E/bin/python scripts/pushforward_v2.py train --arm $A --seed $K --steps 4000 --out $O/${A}_s$K; rm -f $O/${A}_s$K/state.pt; tar -cf $O.tmp -C $O . && mv $O.tmp /pub/ynagaraj/pf_results.tar; date; done
}
( main ) && echo DONE || echo RUN_FAILED
