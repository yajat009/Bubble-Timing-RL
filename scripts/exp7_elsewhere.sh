#!/bin/bash
# Run Exp 7 on a machine without Slurm (one NVIDIA GPU, 24 GB or more), after unpacking exp7_pack.tar into / :
#   sudo chown -R $USER /pub && cd /pub/ynagaraj/Bubble-Timing-RL
#   nohup bash scripts/exp7_elsewhere.sh 2 "riselocal 0" "riselocal 1" "riselocal 2" > exp7.log 2>&1 &
# First argument: how many runs at the same time (each needs up to 16 GB of GPU memory). Safe to start again: runs continue.
# Results to copy back: /pub/ynagaraj/exp7_results.tar (written at the end; "ALL FINISHED" in the log).
set -uo pipefail
N=$1; shift
E=/pub/ynagaraj/envs/bubble
if [ ! -f $E/READY ]; then
    command -v uv >/dev/null || pip install --user -q uv; export PATH=$HOME/.local/bin:$PATH
    uv venv --clear --python 3.11 $E && uv pip install --python $E/bin/python --index-strategy unsafe-best-match -r requirements.txt \
        --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple && touch $E/READY || { echo "SETUP FAILED"; exit 1; }
fi
PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts $E/bin/python -c "
import torch; from bubbleformer_io import load_model
assert torch.cuda.is_available(); load_model('/pub/ynagaraj/bubbleformer_ckpt/Bubbleformer-S-PB-Subcooled.ckpt', 'cuda'); print('CHECK OK', torch.cuda.get_device_name())" || { echo "CHECK FAILED"; exit 1; }
mkdir -p results/posttrain/logs
export OMP_NUM_THREADS=4
printf '%s\n' "$@" | xargs -P $N -I{} bash -c 'set -- {}; for i in 1 2 3; do bash scripts/exp7_run.sbatch $1 $2 >> results/posttrain/logs/elsewhere_$1_s$2.out 2>&1 && break; sleep 20; done; ls /pub/ynagaraj/bubble_posttrain/runs/$1_exp7_s$2/DONE && echo "$1 $2 finished $(date)" || echo "$1 $2 FAILED"'
tar -cf /pub/ynagaraj/exp7_results.tar -C /pub/ynagaraj Bubble-Timing-RL/results/posttrain/exp7 Bubble-Timing-RL/results/posttrain/logs bubble_posttrain/runs bubble_posttrain/eval_rollouts
echo "ALL FINISHED"
