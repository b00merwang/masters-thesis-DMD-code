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
nvidia-smi -L
exec bash -l /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_pool/worker.sh $SLURM_JOB_ID own
