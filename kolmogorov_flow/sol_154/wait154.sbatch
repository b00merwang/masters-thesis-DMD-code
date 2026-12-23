#!/bin/bash
#SBATCH -J kf154_wait
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/wait_%j.out
# Usage: sbatch wait154.sbatch "<expected file counts and bytes from the PC>"
# Waits for the upload from the PC to finish, checks it and the frozen Code 154 file, then submits run154.sbatch.
U=/scratch/bhwang10/k154; D=$U/drive_mirror; C=$U/masters-thesis-DMD
while [ ! -f $D/UPLOAD_COMPLETE ]; do sleep 60; done
GOT=$(for i in 1 2 8 9 10 11 12 13 14 15 32; do d=long_run_$i
  echo -n "$d:$(find $D/$d -type f -name 'diablo.saved.*' | wc -l):$(find $D/$d -type f -name 'diablo.saved.*' -printf '%s\n' | awk '{s+=$1} END{printf "%.0f", s}') "
done; for f in long_71/long_71_bases.mat long_150/choices_150.mat; do echo -n "$f:1:$(stat -c %s $D/$f) "; done)
GOT=$(echo $GOT)
if [ "$GOT" != "$1" ]; then echo "UPLOAD MISMATCH"; echo "expected $1"; echo "got      $GOT"; exit 1; fi
echo "upload verified: $GOT"
echo "85486341e0ba47a52affd4abe587cc7f776768b5165470b2caffdf4fd69ac66b  $C/kolmogorov_flow/kolmogorov_flow_154_fno.m" | sha256sum -c - || exit 1
J=$(sbatch --parsable $C/kolmogorov_flow/sol_154/run154.sbatch) || exit 1
echo "SUBMITTED Code 154 as job $J at $(date '+%-I:%M %p')"
