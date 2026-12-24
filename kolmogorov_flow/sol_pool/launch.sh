#!/bin/bash
# Starts worker.sh inside our own running Slurm jobs: bash launch.sh <job number> ... , run on a compute node where one of our
# long jobs is running (ssh into it): the srun clients started here live as long as that job.
HERE=$(dirname "$(readlink -f "$0")"); export POOL=${POOL:-/scratch/bhwang10/k154/pool}; mkdir -p "$POOL/log"
unset ${!SLURM_@}
for J in "$@"; do
  pgrep -u "$USER" -f "srun --jobid=$J .*worker.sh" > /dev/null && { echo "$J: has a worker already"; continue; }
  INFO=$(scontrol show job "$J" -o) || continue
  C=$(grep -o ' NumCPUs=[0-9]*' <<< "$INFO" | cut -d= -f2); G=""; grep -q 'gres/gpu' <<< "$INFO" && G="--gres=gpu:a100:1"
  nohup setsid srun --jobid=$J --overlap -N1 -n1 -c$C --mem=0 $G bash -l "$HERE/worker.sh" $J >> "$POOL/log/worker_$J.log" 2>&1 < /dev/null &
  echo "$J: worker started"
done
sleep 1
