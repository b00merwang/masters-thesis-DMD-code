#!/bin/bash
# Starts worker.sh inside our own running Slurm jobs: bash launch.sh <job number> ...   (on the login node)
# Each worker is a background process that belongs to its job and ends with it: srun enters the job, and an ssh connection made from
# inside a job to its own node is counted to that job by Slurm.
HERE=$(dirname "$(readlink -f "$0")"); export POOL=${POOL:-/scratch/bhwang10/k154/pool}; python3 "$HERE/pool.py" list > /dev/null
for J in "$@"; do
  N=$(squeue -h -j "$J" -t R -o %N 2>/dev/null); [ -n "$N" ] || { echo "$J: not running"; continue; }
  B=$POOL/beat/$J; [ -e "$B" ] && [ $(( $(date +%s) - $(stat -c %Y "$B") )) -lt 180 ] && { echo "$J: has a worker already"; continue; }
  timeout 60 srun --jobid=$J --overlap -N1 -n1 -c1 ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$N" \
    "export POOL=$POOL; nohup setsid bash -l $HERE/worker.sh $J >> $POOL/log/worker_$J.log 2>&1 < /dev/null & sleep 1" < /dev/null 2>/dev/null
  sleep 1; [ -e "$B" ] && echo "$J on $N: worker started" || echo "$J on $N: NO WORKER"
done
