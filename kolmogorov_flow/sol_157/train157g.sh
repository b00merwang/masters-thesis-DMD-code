#!/bin/bash
# Usage: bash train157g.sh [--check] <modes> <width> <passes> <seed>; prints the job id (the id of the job already queued
# for this network, if there is one). --check only tests that the network has not been submitted 3 times already.
# 36-hour limit for at most 24 hours of training (longer settings are refused by the code before training), checkpoint
# every 30 minutes, so a resubmitted network resumes. C157_DRY=1: dry-run folder.
C=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157; S=$C/run157g.sbatch; source $C/attempts.sh
CHECK=0; [ "$1" = --check ] && { CHECK=1; shift; }
M=$1; W=$2; P=$3; SD=$4
if [ "$C157_DRY" = 1 ]; then OUT=/scratch/bhwang10/k154/drive_mirror/long_157g_dry; else OUT=/scratch/bhwang10/k154/drive_mirror/long_157g; fi
mkdir -p $OUT; NAME=kf157g_m${M}_w${W}_p${P}_s${SD}; j=$(queued $NAME)
if [ $CHECK = 1 ]; then [ -n "$j" ] && exit 0; over_limit $OUT/attempts.txt $NAME && exit 1; exit 0; fi
[ -n "$j" ] && { echo $j; exit 0; }
over_limit $OUT/attempts.txt $NAME && { echo "STOP: $NAME was submitted 3 times without a result" >&2; exit 1; }
echo $NAME >> $OUT/attempts.txt
[ "$C157_DRY" = 1 ] && L="--gres=none -p htc -t 0-01:00:00" || L="-t 1-12:00:00" # the dry run uses CPU nodes
sbatch --parsable -J $NAME $L --export=ALL,C157_MODE=train,C157_M=$M,C157_W=$W,C157_P=$P,C157_SEED=$SD $S
