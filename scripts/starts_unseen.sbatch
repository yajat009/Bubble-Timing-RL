#!/bin/bash
# Start points for the final check at the unseen Twall 85 and 117 (Block 3P): 40 each, from the downloaded 512 x 512 files. Free CPU partition, a minute.
#SBATCH --job-name=pf-starts
#SBATCH --account=ynagaraj
#SBATCH --partition=free
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/pub/ynagaraj/pushforward/starts_unseen.out
set -euo pipefail
export PYTHONPATH=/pub/ynagaraj/Bubbleformer:scripts; E=/pub/ynagaraj/envs/bubble/bin/python; D=/pub/ynagaraj/bubbleml2/PoolBoiling-Subcooled-FC72-2D
for t in 85 117; do [ $(sort -u $D/Twall_${t}_fields512.done | wc -l) = 21 ]; $E -c "import numpy as np; a=np.load('$D/Twall_${t}_fields512.npy', mmap_mode='r'); print($t, a.shape, np.isfinite(a[::97]).all(), float((a[::97, 0] > 0).mean()))"; done
$E scripts/pushforward_v2.py starts --unseen --used-starts --out /pub/ynagaraj/pushforward; echo STARTS_DONE
