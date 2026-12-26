#!/bin/bash
# Queues workers of 4 hours on any suitable type of GPU: bash short_workers.sh <how many>   (on the login node)
# The partition htc also reaches the GPUs that belong to research groups, and short jobs get one within hours when a day-long job
# waits for days. Networks in training save checkpoints, so another worker goes on with them. What a type of GPU may do is in
# worker.sbatch. Left out: GPUs with 24 GB or less, and the L40S (0.64 s per training step of the U-Net; A100 80 GB 0.33, A100 40 GB
# 0.38, RTX PRO 6000 0.30). --time-min: the scheduler may cut a worker down to 2 hours if it can start earlier that way.
HERE=$(dirname "$(readlink -f "$0")")
for i in $(seq "${1:-1}"); do
  sbatch -J kfpool4h -p htc -t 0-04:00:00 --time-min=0-02:00:00 --gres=gpu:1 --constraint="${2:-a100_80|a100_40|h100|rtxpro6000}" --mem=64G \
    "$HERE/worker.sbatch"
done
