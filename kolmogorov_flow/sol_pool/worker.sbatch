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
# What this type of GPU may do: the A100 80 GB everything. The H100 trains, but not the first network of an FNO setting, because
# the 24-hour cap is measured on the A100. Every other type only trains the networks in half precision (U-Net, diffusion).
case "$GPU" in
  *A100*80GB*) ;;
  *H100*) export POOL_ONLY='^kf157(h_lr|d_train|[bfg]_m.*_s[2-5]$)' ;;
  *) export POOL_ONLY='^kf157(h_lr|d_train)' ;;
esac
exec bash -l /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_pool/worker.sh $SLURM_JOB_ID own
