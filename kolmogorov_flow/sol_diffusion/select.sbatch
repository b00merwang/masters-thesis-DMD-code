#!/bin/bash
#SBATCH -J kf_diff_select
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00
#SBATCH -o logs/select_%A_%a.out
#SBATCH --array=0-8
module load mamba/latest
source activate kfdiff
LRS=(1e-4 2e-4 4e-4); STEPS=(20 50 100)
LR=${LR:-${LRS[$((SLURM_ARRAY_TASK_ID / 3))]}}; ST=${ST:-${STEPS[$((SLURM_ARRAY_TASK_ID % 3))]}}
python forecast.py --model runs/lr$LR/model.pt --split holdout --steps $ST --out sel_lr${LR}_s${ST}.json
