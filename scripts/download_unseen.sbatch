#!/bin/bash
# Twall 85 and 117 at 512 x 512 from BubbleML 2.0 on Hugging Face (about 4.2 GB each), for the final check of Block 3P at unseen Twall. Free CPU partition; resumable.
#SBATCH --job-name=dl-unseen
#SBATCH --account=ynagaraj
#SBATCH --partition=free
#SBATCH --array=85,117
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --open-mode=append
#SBATCH --output=/pub/ynagaraj/pushforward/download_%a.out
set -euo pipefail
date; hostname; /pub/ynagaraj/envs/bubble/bin/python scripts/download_fullres_v2.py $SLURM_ARRAY_TASK_ID; date; echo DOWNLOAD_DONE
