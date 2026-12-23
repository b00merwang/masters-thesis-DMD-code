#!/bin/bash
# Usage on Sol: bash setup154.sh "<expected file counts and bytes>" <SHA-256 of kolmogorov_flow_154_fno.m>
# Prepares /scratch/bhwang10/k154 (a clone of the code) and queues wait154.
set -e
U=/scratch/bhwang10/k154; C=/scratch/bhwang10/masters-thesis-DMD-code
mkdir -p $U/drive_mirror
[ -d $U/masters-thesis-DMD ] || git clone -q $C $U/masters-thesis-DMD
git -C $U/masters-thesis-DMD pull -q --ff-only
git -C $U/masters-thesis-DMD log --oneline -1
for j in $(squeue -h -u $USER -n kf154_wait -o %i); do scancel $j; echo "cancelled old wait154 $j"; done
W=$(sbatch --parsable $C/kolmogorov_flow/sol_154/wait154.sbatch "$1" "$2")
echo "QUEUED wait154 $W"
