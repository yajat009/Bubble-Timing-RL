#!/bin/bash
# Submit the Exp 5 reward runs to free-gpu (from the repo root on HPC3): bash scripts/exp5_submit_free.sh
# free-gpu costs no allocation, but a job can be stopped when a paying job needs the node. Each run is therefore a chain
# of 4 jobs: a later job starts only if the one before it did not finish, and continues from its last iteration.
# (A job that finds the run finished exits at once.) R3d and R4 come first: they carry the main comparison.
set -euo pipefail
for R in R3d R4 R2; do for S in 0 1 2; do
    DEP=""; IDS=""
    for LINK in 1 2 3 4; do
        ID=$(sbatch --parsable -p free-gpu -A ynagaraj --time=08:00:00 $DEP -J e5-$R-s$S scripts/exp5_run.sbatch $R $S </dev/null)
        DEP="--dependency=afternotok:$ID --kill-on-invalid-dep=yes"; IDS="$IDS $ID"
    done
    echo "$R seed $S:$IDS"
done; done
