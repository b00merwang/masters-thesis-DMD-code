#!/bin/bash
# Usage on Sol: bash submit157b.sh <SHA-256 of kolmogorov_flow_157b_fno.m>   (dry run: bash submit157b.sh dry)
# Queues data preparation -> the rule stage, which trains every network it needs in parallel and reruns itself.
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; S=$C/sol_157/run157b.sbatch
if [ "$1" = dry ]; then
  P=$(sbatch --parsable -J kf157b_dry_prep -t 0-03:00:00 --export=ALL,C157_DRY=1,C157_MODE=prep $S)
  Z=$(sbatch --parsable --dependency=afterok:$P --export=ALL,C157_DRY=1,C157_MODE=choose $C/sol_157/choose157b.sbatch)
  echo "DRY prep $P choose $Z"; exit 0
fi
echo "$1  $C/kolmogorov_flow_157b_fno.m" | sha256sum -c -
test -f $U/drive_mirror/long_154/choices_154.mat
P=$(sbatch --parsable -J kf157b_prep -p public --gres=none -c 16 --mem=64G -t 0-08:00:00 --export=ALL,C157_MODE=prep $S)
Z=$(sbatch --parsable --dependency=afterok:$P --export=ALL,C157_MODE=choose $C/sol_157/choose157b.sbatch)
echo "QUEUED prep $P, rule $Z"
