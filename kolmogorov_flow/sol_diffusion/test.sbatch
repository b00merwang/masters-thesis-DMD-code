#!/bin/bash
#SBATCH -J kf_diff_test
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-12:00:00
#SBATCH -o logs/test_%j.out
source env.sh
LR=$(python -c "import json;print(json.load(open('choice.json'))['lr_tag'])")
ST=$(python -c "import json;print(json.load(open('choice.json'))['steps'])")
python forecast.py --model runs/lr$LR/model.pt --split test --data kf128_test34.h5 --steps $ST --out test34
