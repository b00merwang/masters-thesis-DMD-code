#!/bin/bash
# Usage on Sol: bash submit157c.sh <SHA-256 of kolmogorov_flow_157c_reservoir.m>   (dry run: bash submit157c.sh dry)
# Needs Code 157a's coordinates (stage 1) and, for the real run, Code 155's choices and state file.
set -e
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow
if [ "$1" = dry ]; then
  test -f $U/drive_mirror/long_157a_dry/coords_157a.mat
  Z=$(sbatch --parsable --export=ALL,C157_DRY=1,C157_MODE=choose $C/sol_157/choose157c.sbatch); echo "DRY choose $Z"; exit 0
fi
echo "$1  $C/kolmogorov_flow_157c_reservoir.m" | sha256sum -c -
test -f $U/drive_mirror/long_157a/coords_157a.mat; test -f $U/drive_mirror/long_155/choices_155.mat; test -f $U/drive_mirror/long_155/state_155.mat
Z=$(sbatch --parsable --export=ALL,C157_MODE=choose $C/sol_157/choose157c.sbatch); echo "QUEUED rule $Z"
