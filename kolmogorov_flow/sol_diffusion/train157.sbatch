#!/bin/bash
#SBATCH -J kf157d_train
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-12:00:00
#SBATCH -o logs/train157_%x_%j.out
# Code 157 diffusion training: sbatch --export=ALL,LR=2e-4,STEPS=200000,SEED=1 train157.sbatch
# (200k steps take about 18.5 hours at the measured 0.333 s per step; 36-hour limit; checkpoints every 5,000 steps,
# so a resubmitted job resumes where it stopped)
source env.sh
OUT=runs157/lr${LR}_$((STEPS / 1000))k_s${SEED}
python train157.py --lr $LR --steps $STEPS --seed $SEED --out $OUT
