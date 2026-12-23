#!/bin/bash
# Usage on Sol: bash submit157a.sh <SHA-256 of kolmogorov_flow_157a_edmd.m>   (dry run: bash submit157a.sh dry)
# Queues projection -> the 18 starting grid settings in parallel -> the rule, which submits any grid extensions and
# then the refit itself. The dry run submits the same jobs with C157_DRY=1 (reusing its projection if there is one).
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; S=$C/sol_157/run157a.sbatch
if [ "$1" = dry ]; then export C157_DRY=1; OUT=$U/drive_mirror/long_157a_dry; N0="300 600 1200"
else unset C157_DRY; OUT=$U/drive_mirror/long_157a; N0="30000 60000 120000"; echo "$1  $C/kolmogorov_flow_157a_edmd.m" | sha256sum -c -; fi
mkdir -p $OUT; P=""
if [ "$1" = dry ] && [ -f $OUT/coords_157a.mat ]; then echo "DRY: reusing $OUT/coords_157a.mat"
else P=$(sbatch --parsable -J kf157a_project -c 16 --mem=64G -t 0-08:00:00 --export=ALL,C157_MODE=project $S); export SBATCH_DEPENDENCY=afterok:$P; fi
J=""
for R in 1000 2000; do for N in $N0; do for SC in 0.0625 0.125 0.25; do
  j=$(bash $C/sol_157/job157a.sh eval $R $N $SC); J="$J:$j"
done; done; done
unset SBATCH_DEPENDENCY
Z=$(sbatch --parsable --dependency=afterany$J --export=ALL,C157_MODE=choose $C/sol_157/choose157a.sbatch)
echo "QUEUED project ${P:-reused}, 18 settings$J, rule $Z"
