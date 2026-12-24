#!/bin/bash
#SBATCH -J kf159_test
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH -o /scratch/bhwang10/k154/log_159_%x_%j.out
# Forecasts of one local EDMD on one test run for Code 157e, only once everything is frozen: --export=ALL,KIND=a,RUN=35
# (submitted by submit157e.sh; dry run: DRY=1, dry models and runs 8 and 9). The free run is made on the first run only.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; D=/scratch/bhwang10/k154/drive_mirror; SD=$C/sol_diffusion
cd $SD; source env.sh; cd $C/sol_159; set -e
if [ "$DRY" = 1 ]; then O=$D/long_159_dry; T=$SD/kf128_test3536_dry.h5; X=--dry; FIRST=8
else O=$D/long_159; T=$SD/kf128_test3536.h5; X=; FIRST=35; test -f $D/long_157/frozen_157.txt; fi
[ "$RUN" = $FIRST ] && X="$X --free_run"
python forecast159.py --choice $O/choice159$KIND.json --data $T --run $RUN --out $O/test159${KIND}_run$RUN $X
