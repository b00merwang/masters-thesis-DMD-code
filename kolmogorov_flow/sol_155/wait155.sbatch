#!/bin/bash
#SBATCH -J kf155_wait
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 0-06:00:00
#SBATCH -o /scratch/bhwang10/k154/wait155_%j.out
# Usage: sbatch wait155.sbatch "<expected run 33 file count and bytes>" <SHA-256 of kolmogorov_flow_155_reservoir.m>
# Waits for the run 33 upload, checks it and the Code 155 file, then submits the dry run and, only if it succeeds, the real run.
U=/scratch/bhwang10/k154; D=$U/drive_mirror; C=$U/masters-thesis-DMD
while [ ! -f $D/UPLOAD33_COMPLETE ]; do sleep 60; done
d=long_run_33; GOT="$d:$(find $D/$d -type f -name 'diablo.saved.*' | wc -l):$(find $D/$d -type f -name 'diablo.saved.*' -printf '%s\n' | awk '{s+=$1} END{printf "%.0f", s}')"
if [ "$GOT" != "$1" ]; then echo "UPLOAD MISMATCH"; echo "expected $1"; echo "got      $GOT"; exit 1; fi
echo "upload verified: $GOT"
echo "$2  $C/kolmogorov_flow/kolmogorov_flow_155_reservoir.m" | sha256sum -c - || exit 1
S=$C/kolmogorov_flow/sol_155/run155.sbatch
Y=$(sbatch --parsable --export=ALL,C155_DRY=1 -t 0-02:00:00 $S) || exit 1
J=$(sbatch --parsable --dependency=afterok:$Y $S) || exit 1
echo "SUBMITTED dry run $Y, then real run $J (starts only if the dry run succeeds) at $(date '+%-I:%M %p')"
