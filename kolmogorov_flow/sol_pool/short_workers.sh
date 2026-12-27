#!/bin/bash
# Queues workers of 4 hours on any suitable type of GPU: bash short_workers.sh <at most how many>   (on the login node, or by worker.sbatch)
# The limits, looked up before every request: at most 6 requests wait, and never more than one for every two pieces of GPU work left;
# running and waiting workers together are at most the pieces of GPU work left plus 6. A worker that starts passes 1 but tops up to
# the limits, so the row does not die out. Change WAIT below for another limit; it applies at once, also to workers already waiting.
# The partition htc also reaches the GPUs that belong to research groups, and short jobs get one within hours when a day-long job
# waits for days. Networks in training save checkpoints, so another worker goes on with them. What a type of GPU may do is in
# worker.sbatch. Left out: GPUs with 24 GB or less, and the L40S (0.64 s per training step of the U-Net; A100 80 GB 0.33, A100 40 GB
# 0.38, RTX PRO 6000 0.30). --time-min: the scheduler may cut a worker down to 2 hours if it can start earlier that way.
WAIT=6
HERE=$(dirname "$(readlink -f "$0")"); export POOL=${POOL:-/scratch/bhwang10/k154/pool}
MOST=${1:-1}; [ -n "$SLURM_JOB_ID" ] && MOST=$WAIT
for i in $(seq "$MOST"); do
  WORK=$(/usr/bin/python3 -c "import sys; sys.path.insert(0, '$HERE'); import pool; print(sum(bool(j['gpus']) and j['state'] in ('WAITING', 'RUNNING') for j in pool.load().values()))") || exit 1
  Q=$(squeue -u "$USER" -h -n kfpool,kfpool4h -t PD,R,CF -o %t) || exit 1
  ALL=$(grep -c . <<< "$Q"); PD=$(grep -c PD <<< "$Q"); CAP=$(( (WORK + 1) / 2 )); [ $CAP -gt $WAIT ] && CAP=$WAIT
  if [ "$PD" -ge $CAP ] || [ "$ALL" -ge $((WORK + WAIT)) ]; then echo "enough GPU requests: $WORK pieces of work, $PD of $ALL workers waiting"; break; fi
  [ -n "$DRY" ] && { echo "would request one: $WORK pieces of work, $PD of $ALL workers waiting"; break; }
  sbatch -J kfpool4h -p htc -t 0-04:00:00 --time-min=0-02:00:00 --gres=gpu:1 --constraint="${2:-a100_80|a100_40|h100|rtxpro6000}" --mem=64G \
    "$HERE/worker.sbatch"
done
