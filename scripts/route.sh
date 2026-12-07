#!/bin/bash
# Run one resumable GPU job until it is finished: free-gpu first; after a cancellation, the class allocation if it can pay, else free-gpu.
#   bash scripts/route.sh <try> <name> <file that exists when finished> <sbatch script> [arguments]
# Try 1 is called by hand on the login node. After each GPU job, a small CPU job calls this script again with the next try.
set -uo pipefail
TRY=$1; NAME=$2; DONE=$3; shift 3
[ -f "$DONE" ] && { echo "$NAME finished"; exit 0; }
[ $TRY -gt 60 ] && { echo "$NAME: 60 tries used"; exit 1; }      # in the daytime, free-gpu often stops a job within 2 minutes
WHERE="-p free-gpu -A ynagaraj"
if [ $TRY -gt 1 ]; then
    LEFT=$(sbank balance statement -a eecs195221_class_gpu 2>/dev/null </dev/null | awk -F'|' '/CLASS_GPU/ {n=split($2, a, " "); gsub(",", "", a[n]); print a[n]}')
    MINE=$(squeue -h -u $USER -p gpu -o %i </dev/null | wc -l)
    # One class job may use 4 h x 38 units = 152. Count the jobs that are already there.
    # The Exp 6 confirmation (e6c) comes first: it needs only 60 units left, and the others leave 350 units until it is finished.
    NEED=152; [[ $NAME == e6c* ]] && { NEED=60; MINE=0; } || { squeue -h -u $USER -o %j </dev/null | grep -q '^e6c' && NEED=502; }
    [[ "${LEFT:-0}" =~ ^[0-9]+$ ]] && [ $((LEFT - 152 * MINE)) -ge $NEED ] && WHERE="-p gpu -A eecs195221_class_gpu --time=04:00:00"
fi
ID=$(sbatch --parsable $WHERE -J $NAME "$@" </dev/null) || { echo "submit failed"; exit 1; }
NEXT=$(sbatch --parsable -p free -A ynagaraj -c 1 --mem=1G -t 0:10:00 -J route-$NAME -o results/posttrain/logs/route_${NAME}_%j.out \
    --dependency=afterany:$ID --wrap "bash scripts/route.sh $((TRY + 1)) $NAME $DONE $*" </dev/null)
echo "$NAME try $TRY: $ID ($WHERE), next check $NEXT"
