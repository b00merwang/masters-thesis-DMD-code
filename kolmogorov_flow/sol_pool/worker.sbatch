#!/bin/bash
#SBATCH -J kfpool
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 1-12:00:00
#SBATCH -o /scratch/bhwang10/k154/pool/log/worker_%j.log
# A new GPU job that only does waiting work from the list (pool.py) and ends after 30 minutes without any.
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "$GPU"
# A 4-hour worker that starts puts a new one in the queue, as long as fewer than 16 wait and the list still has work for a GPU.
SP=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_pool; export POOL=${POOL:-/scratch/bhwang10/k154/pool}
if [ "$SLURM_JOB_NAME" = kfpool4h ] && [ ! -e "$POOL/STOP" ] && [ "$(squeue -u "$USER" -h -t PD -n kfpool4h | wc -l)" -lt 16 ] &&
   /usr/bin/python3 -c "import sys; sys.path.insert(0, '$SP'); import pool; sys.exit(not any(j['gpus'] and j['state'] in ('WAITING', 'RUNNING') for j in pool.load().values()))"; then
  bash $SP/short_workers.sh 1
fi
# What this type of GPU may do: the A100 80 GB everything. The 24-hour cap is measured on the A100, so other types get no first
# network of a new FNO setting. The H100 trains everything else, the RTX PRO 6000 what runs in PyTorch, the A100 40 GB only the
# networks in half precision (U-Net, diffusion).
case "$GPU" in
  *A100*80GB*) ;;
  *H100*) export POOL_ONLY='^kf157(h_lr|d_train|d_test|b_m24_|[bfg]_m.*_s[2-5]$)|^kf159_a-4096-.*_s[2-5]$' ;;
  *"RTX PRO 6000"*) export POOL_ONLY='^kf157(h_lr|d_train|d_test)|^kf159_a-4096-.*_s[2-5]$' ;;
  *) export POOL_ONLY='^kf157(h_lr|d_train|d_test)' ;;
esac
exec bash -l /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_pool/worker.sh $SLURM_JOB_ID own
