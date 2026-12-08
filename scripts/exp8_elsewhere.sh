#!/bin/bash
# Run parts of Exp 8 on a machine without Slurm (NVIDIA GPU, 24 GB or more), after unpacking exp8_pack.tar into / :
#   sudo chown -R $USER /pub && cd /pub/ynagaraj/Bubble-Timing-RL
#   nohup bash scripts/exp8_elsewhere.sh 2 "a amplitude 0" "b search 0" ... > exp8.log 2>&1 &
# First argument: runs at the same time per GPU (each needs up to 16 GB of GPU memory). Then one item per run: part (a or b), arm, seed.
# Safe to start again: runs continue. Results: /pub/ynagaraj/exp8_results.tar, written again after every finished run ("ALL FINISHED" at the end).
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
mkdir -p results/posttrain/logs results/posttrain/exp8 /pub/ynagaraj/bubble_posttrain/runs /pub/ynagaraj/bubble_posttrain/eval_rollouts
export OMP_NUM_THREADS=4
one() {     # part arm seed
    local D=/pub/ynagaraj/bubble_posttrain/runs/$([ $1 = a ] && echo easy_$2_s$3 || echo $2_s$3)/DONE
    for i in 1 2 3; do bash scripts/exp8$1_run.sbatch $2 $3 >> results/posttrain/logs/elsewhere_$1_$2_s$3.out 2>&1 && break; sleep 20; done
    [ -f $D ] && echo "$* finished $(date)" || echo "$* FAILED, see results/posttrain/logs/elsewhere_$1_$2_s$3.out"
    flock /pub/ynagaraj/tar.lock bash -c 'tar -cf /pub/ynagaraj/exp8_results.tmp -C /pub/ynagaraj Bubble-Timing-RL/results/posttrain/exp8 Bubble-Timing-RL/results/posttrain/logs bubble_posttrain/runs bubble_posttrain/eval_rollouts; mv /pub/ynagaraj/exp8_results.tmp /pub/ynagaraj/exp8_results.tar'
}
export -f one
printf '%s\n' "$@" | xargs -P $N -I{} bash -c 'one {}'
echo "ALL FINISHED"
