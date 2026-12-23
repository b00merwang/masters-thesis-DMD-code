#!/bin/bash
#SBATCH -J kf157d_select
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/select157_%x_%j.out
# Code 157d hold-out selection of one network at one sampling-step count (Code 156's forecast.py, unchanged):
# sbatch --export=ALL,TAG=2e-4,K=200000,ST=50 select157.sbatch   (about 5 hours at 100 sampling steps, 10 at 200; 24-hour limit)
source env.sh
python select157_paths.py $TAG $K $ST > /tmp/sel157_$SLURM_JOB_ID.txt
read MODEL OUT < /tmp/sel157_$SLURM_JOB_ID.txt
python forecast.py --model $MODEL --split holdout --steps $ST --out $OUT
