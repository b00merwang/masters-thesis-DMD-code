#!/bin/bash
# Queues workers of 4 hours on any suitable type of GPU: bash short_workers.sh <how many>   (on the login node)
# The partition htc also reaches the GPUs that belong to research groups, and short jobs get one within hours when a day-long job
# waits for days. They only train U-Nets and diffusion networks, which save a checkpoint every 5,000 steps, so another worker goes
# on with them. The FNOs and the local EDMDs compute in double precision and stay on the A100s. Left out: GPUs with 24 GB
# or less, and the L40S (0.64 s per training step; A100 80 GB 0.33, A100 40 GB 0.38, RTX PRO 6000 0.30).
HERE=$(dirname "$(readlink -f "$0")")
for i in $(seq "${1:-1}"); do
  sbatch -J kfpool4h -p htc -t 0-04:00:00 --gres=gpu:1 --constraint="a100_80|a100_40|h100|rtxpro6000" --mem=64G \
    --export=ALL,POOL_ONLY="^kf157[dh]_(lr|train)" "$HERE/worker.sbatch"
done
