#!/bin/bash
#SBATCH -J kf_diff_smoke
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/smoke_%j.out
module load mamba/latest
source activate kfdiff
python train.py --smoke --out runs/smoke
python forecast.py --model runs/smoke/model.pt --split holdout --steps 4 --nsub 2 --members 2 --out sel_smoke.json
echo SMOKE-OK
