#!/bin/bash
# Usage on Sol: bash submit157a.sh <SHA-256 of kolmogorov_flow_157a_edmd.m>   (real run; dry run: bash submit157a.sh dry)
# Queues projection -> the 18 grid settings in parallel -> the rule, refits and two-scale; each waits for the one before.
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; S=$C/sol_157/run157a.sbatch
if [ "$1" = dry ]; then
  P=$(sbatch --parsable -J kf157a_dry_project -c 8 --mem=32G -t 0-02:00:00 --export=ALL,C157_DRY=1,C157_MODE=project $S)
  E=$(sbatch --parsable -J kf157a_dry_eval -c 8 --mem=32G -t 0-01:00:00 --dependency=afterok:$P --export=ALL,C157_DRY=1,C157_MODE=eval,C157_RANK=1000,C157_N=600,C157_SCALE=0.125 $S)
  Z=$(sbatch --parsable -J kf157a_dry_choose -c 8 --mem=32G -t 0-03:00:00 --dependency=afterok:$E --export=ALL,C157_DRY=1,C157_MODE=choose $S)
  echo "DRY project $P eval $E choose $Z"; exit 0
fi
echo "$1  $C/kolmogorov_flow_157a_edmd.m" | sha256sum -c -
P=$(sbatch --parsable -J kf157a_project -c 16 --mem=64G -t 0-08:00:00 --export=ALL,C157_MODE=project $S)
J=""
for R in 1000 2000; do for N in 30000 60000 120000; do for SC in 0.0625 0.125 0.25; do
  j=$(SBATCH_DEPENDENCY=afterok:$P bash $C/sol_157/eval157a.sh $R $N $SC); J="$J:$j"
done; done; done
Z=$(sbatch --parsable --dependency=afterok$J --export=ALL,C157_MODE=choose $C/sol_157/choose157a.sbatch)
echo "QUEUED project $P, 18 settings$J, choose $Z"
