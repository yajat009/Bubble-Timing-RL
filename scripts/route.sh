#!/bin/bash
# Run one resumable GPU job until it is finished: free-gpu first; after a cancellation, the class allocation if it can pay, else free-gpu.
#   bash scripts/route.sh <try> <name> <file that exists when finished> <sbatch script> [arguments]
# (On the standard partition: on "free", the small job itself was once stopped, and the run was not continued.)
# Try 1 is called by hand on the login node. After each GPU job, a small CPU job calls this script again with the next try.
set -uo pipefail
TRY=$1; NAME=$2; DONE=$3; shift 3
[ -f "$DONE" ] && { echo "$NAME finished"; exit 0; }
[ $TRY -gt 60 ] && { echo "$NAME: 60 tries used"; exit 1; }      # in the daytime, free-gpu often stops a job within 2 minutes
WHERE="-p free-gpu -A ynagaraj"
if [ $TRY -gt 1 ]; then
    LEFT=$(sbank balance statement -a eecs195221_class_gpu 2>/dev/null </dev/null | awk -F'|' '/CLASS_GPU/ {n=split($2, a, " "); gsub(",", "", a[n]); print a[n]}')
    # Units that my class jobs may still use: 38 per hour of their remaining time limit.
    MINE=$(squeue -h -u $USER -p gpu -o %L </dev/null | awk -F'[-:]' '{s=0; for (i=1; i<=NF; i++) s=s*60+$i; h+=s/3600} END {print int(38*h)}')
    case $NAME in a1*) HOURS=1;; *) HOURS=4;; esac
    [[ "${LEFT:-0}" =~ ^[0-9]+$ ]] && [ $((LEFT - MINE)) -ge $((38 * HOURS)) ] && WHERE="-p gpu -A eecs195221_class_gpu --time=0$HOURS:00:00"
fi
ID=$(sbatch --parsable $WHERE -J $NAME "$@" </dev/null) || { echo "submit failed"; exit 1; }
NEXT=$(sbatch --parsable -p standard -A ynagaraj -c 1 --mem=1G -t 0:10:00 -J route-$NAME -o results/posttrain/logs/route_${NAME}_%j.out \
    --dependency=afterany:$ID --wrap "bash scripts/route.sh $((TRY + 1)) $NAME $DONE $*" </dev/null)
echo "$NAME try $TRY: $ID ($WHERE), next check $NEXT"
