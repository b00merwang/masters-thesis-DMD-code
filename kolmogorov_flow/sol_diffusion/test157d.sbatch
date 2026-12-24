#!/bin/bash
#SBATCH -J kf157d_test
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/test157_%x_%j.out
# Code 157e's diffusion forecasts of one network on one sealed run (forecast157.py), only once every Code 157 model is
# frozen: sbatch --export=ALL,SEED=1,RUN=35 test157d.sbatch. Network and sampling steps from choice157d.json; the free
# run for seed 1 on run 35 only. About 6 hours at 50 sampling steps (24 at 200); 2-day limit. forecast157_resume.py runs
# forecast157.py so that a stopped job goes on where it was.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
set -e
test -f /scratch/bhwang10/k154/drive_mirror/long_157/frozen_157.txt
read MODEL ST < <(python -c "import json; c = json.load(open('choice157d.json')); print(c['models'][$SEED - 1], c['sampling_steps'])")
FR=""; if [ "$SEED" = 1 ] && [ "$RUN" = 35 ]; then FR=--free_run; fi
python forecast157_resume.py --model $MODEL --data kf128_test3536.h5 --run $RUN --steps $ST --seed $SEED $FR --out test157/seed${SEED}_run${RUN}
