#!/bin/bash
#SBATCH -J kf_diff_test
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-08:00:00
#SBATCH -o logs/test_%j.out
module load mamba/latest
source activate kfdiff
LR=$(python -c "import json;print(json.load(open('choice.json'))['lr'])")
ST=$(python -c "import json;print(json.load(open('choice.json'))['steps'])")
python forecast.py --model runs/lr$LR/model.pt --split test --data kf128_test34.h5 --steps $ST --out test34
