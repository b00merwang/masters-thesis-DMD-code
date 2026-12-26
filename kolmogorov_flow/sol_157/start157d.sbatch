#!/bin/bash
#SBATCH -J kf157d_export
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-01:30:00
#SBATCH -o /scratch/bhwang10/k154/log_157d_%x_%j.out
# In the list of sol_pool, after both checks: starts the early diffusion forecasts only if the checks passed and the diffusion model is frozen.
# Usage: sbatch --dependency=afterok:<check>:<export check> start157d.sbatch <log of the check> <log of the export check>
set -e
U=/scratch/bhwang10/k154; P=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; D=$U/drive_mirror/long_157
grep -q "^EARLY CHECK PASSED" "$1"; grep -q "^EXPORT CHECK PASSED" "$2"; test -f $D/frozen_157d.txt; echo "both checks passed"
unset C157_DRY; bash $P/sol_157/early_export157d.sbatch; test -f $D/early_export_done.txt
cd $P/sol_diffusion
for SEED in 1 2 3 4 5; do for RUN in 35 36; do sbatch --parsable -J kf157d_test_s${SEED}_r${RUN} --export=ALL,SEED=$SEED,RUN=$RUN early157d.sbatch; done; done
