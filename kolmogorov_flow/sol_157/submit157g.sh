#!/bin/bash
# Usage on Sol: bash submit157g.sh <SHA-256 of kolmogorov_flow_157g_fno128_two.m>   (dry run: bash submit157g.sh dry)
# Queues data preparation (CPU) -> the rule stage, which trains every network it needs in parallel and reruns itself.
# The dry run submits the same jobs with C157_DRY=1.
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; S=$C/sol_157/run157g.sbatch
if [ "$1" = dry ]; then export C157_DRY=1
else unset C157_DRY; echo "$1  $C/kolmogorov_flow_157g_fno128_two.m" | sha256sum -c -; test -f $U/drive_mirror/long_154/choices_154.mat; test -f $U/drive_mirror/long_157f/prep_157f.mat; fi
P=$(sbatch --parsable -J kf157g_prep --gres=none -c 16 --mem=96G -t 0-03:00:00 --export=ALL,C157_MODE=prep $S)
Z=$(sbatch --parsable --dependency=afterok:$P --export=ALL,C157_MODE=choose $C/sol_157/choose157g.sbatch)
echo "QUEUED prep $P, rule $Z${C157_DRY:+ (dry run)}"
