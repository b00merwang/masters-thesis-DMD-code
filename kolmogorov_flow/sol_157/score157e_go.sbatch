#!/bin/bash
#SBATCH -J kf157e_score_go
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 0-00:10:00
#SBATCH -o /scratch/bhwang10/k154/log_157e_%x_%j.out
# Last piece of the common test in the list of sol_pool: once all forecasts have ended it checks that they exist and hands the scoring
# (128 GB of memory, no GPU) to Slurm. Submitted by submit157e.sh.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; SD=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion; D=$U/drive_mirror
bad=0; need() { [ -e "$1" ] || { echo "missing: $1"; bad=1; }; }
need $D/long_157/forecasts_157.mat
for R in 35 36; do
  for S in 1 2 3 4 5; do need $SD/test157/seed${S}_run$R/scores.json; done
  need $SD/test157h/run$R/scores.json
  for K in a b; do need $D/long_159/test159${K}_run$R/scores.json; done
done
[ $bad = 0 ] || { echo "STOP: the scoring is not submitted"; exit 1; }
PATH=${PATH//$POOL\/bin:/}; type -P sbatch; unset C157_DRY
sbatch -J kf157e_score -c 8 --mem=128G -p htc -t 0-04:00:00 --export=ALL,C157_MODE=score $C/sol_157/run157e.sbatch
