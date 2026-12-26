#!/bin/bash
#SBATCH -J kf157e_unseal
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/test157_%x_%j.out
# After every model is frozen and the common test has exported runs 35 and 36: the errors of the ten early diffusion forecasts (unseal157.py)
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
set -e
D=/scratch/bhwang10/k154/drive_mirror/long_157; sha256sum -c --quiet $D/frozen_157d.txt
for RUN in 35 36; do for SEED in 1 2 3 4 5; do
  python unseal157.py --early kf128_test3536_early.h5 --data kf128_test3536.h5 --frozen $D/frozen_157.txt --run $RUN --out test157/seed${SEED}_run$RUN
done; done
