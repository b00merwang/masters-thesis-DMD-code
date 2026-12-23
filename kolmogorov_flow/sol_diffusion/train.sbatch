#!/bin/bash
#SBATCH -J kf_diff_train
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-08:00:00
#SBATCH -o logs/train_%A_%a.out
#SBATCH --array=0-2
module load mamba/latest
source activate kfdiff
LRS=(1e-4 2e-4 4e-4)
LR=${LR:-${LRS[$SLURM_ARRAY_TASK_ID]}}
python train.py --lr $LR --out runs/lr$LR
