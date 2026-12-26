#!/bin/bash
#SBATCH -J kf157d_test
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/test157_%x_%j.out
# Test forecasts of one diffusion network on one sealed run before the other models are finished, without any error shown (forecast157_early.py).
# Needs the list of the frozen diffusion model (freeze157d.sh), whose files must be unchanged. For the list of sol_pool, with SEED and RUN; about 12 hours.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
set -e
grep -v "kf128_trainval.h5" /scratch/bhwang10/k154/drive_mirror/long_157/frozen_157d.txt | sha256sum -c --quiet -
test -f /scratch/bhwang10/k154/drive_mirror/long_157/early_export_done.txt
read MODEL ST < <(python -c "import json; c = json.load(open('choice157d.json')); print(c['models'][$SEED - 1], c['sampling_steps'])")
FR=""; if [ "$SEED" = 1 ] && [ "$RUN" = 35 ]; then FR=--free_run; fi
python forecast157_early.py --model $MODEL --data kf128_test3536_early.h5 --run $RUN --steps $ST --seed $SEED $FR --out test157/seed${SEED}_run${RUN}
