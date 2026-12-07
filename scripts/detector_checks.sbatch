#!/bin/bash
# Label-free checks of the departure detector (CPU only, existing files): sbatch scripts/detector_checks.sbatch
#SBATCH --job-name=det-checks
#SBATCH --account=ynagaraj
#SBATCH --partition=free
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=results/diagnostics/logs_detector_checks_%j.out
set -euo pipefail
export PYTHONPATH=scripts OMP_NUM_THREADS=1
/pub/ynagaraj/envs/bubble/bin/python scripts/detector_checks_v2.py --workers 16
