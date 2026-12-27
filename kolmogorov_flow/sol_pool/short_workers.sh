#!/bin/bash
# Queues workers of 4 hours on a type of GPU that can do the work: bash short_workers.sh <at most how many>. DRY=1 only says what it would do.
# ask.py decides how many are needed now: for work that waits and for work whose GPU has less than 11 minutes left, never more than
# 6 waiting requests. pool.py runs this script every few minutes, from inside the workers.
# The partition htc also reaches the GPUs that belong to research groups, and short jobs get one within hours when a day-long job
# waits for days. Networks in training save checkpoints, so another worker goes on with them. What a type of GPU may do is in
# worker.sbatch. Left out: GPUs with 24 GB or less, and the L40S (0.64 s per training step of the U-Net; A100 80 GB 0.33, A100 40 GB
# 0.38, RTX PRO 6000 0.30). --time-min: the scheduler may cut a worker down to 2 hours if it can start earlier that way.
HERE=$(dirname "$(readlink -f "$0")"); export POOL=${POOL:-/scratch/bhwang10/k154/pool}
[ -e "$POOL/STOP" ] && exit 0
# Inside a worker only the round of pool.py (argument 6, one worker per 4 minutes) may ask. Workers that start at the same moment would
# all see the same need and ask for it several times (December 27, 1:08 AM: 17 requests).
[ -n "$SLURM_JOB_ID" ] && [ "$1" != 6 ] && exit 0
unset POOL_ONLY                                  # what this worker's GPU may do is not true for the next one
OUT=$(/usr/bin/python3 "$HERE/ask.py") || exit 1; read -r N TYPES <<< "$OUT"
[ -z "$SLURM_JOB_ID" ] && [ "$N" -gt "${1:-1}" ] && N=${1:-1}
[ -n "$DRY" ] && { echo "would request $N ($TYPES)"; exit 0; }
for ((i = 0; i < N; i++)); do
  sbatch -J kfpool4h -p htc -t 0-04:00:00 --time-min=0-02:00:00 --gres=gpu:1 --constraint="${2:-$TYPES}" --mem=64G \
    "$HERE/worker.sbatch"
done
