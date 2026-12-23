#!/bin/bash
# Usage: bash job157a.sh [--check] eval|refit <rank> <N> <scale>; prints the job id (the id of the job already queued
# for this setting, if there is one). --check only tests that the setting has not been submitted 3 times already.
# Memory: three n x n doubles (Gram, a product temporary or the Cholesky factor, n = N + rank), ten ridge solutions
# (10 x rank x n doubles) and 16 GiB; at most 460 GiB. Cores and time limit from N (the limit is several times the
# expected time). C157_DRY=1: dry-run folder and small jobs. DEP, if set, is passed to sbatch as --dependency.
C=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157; S=$C/run157a.sbatch; source $C/attempts.sh
CHECK=0; [ "$1" = --check ] && { CHECK=1; shift; }
KIND=$1; R=$2; N=$3; SC=$4
if [ "$C157_DRY" = 1 ]; then OUT=/scratch/bhwang10/k154/drive_mirror/long_157a_dry; else OUT=/scratch/bhwang10/k154/drive_mirror/long_157a; fi
mkdir -p $OUT; NAME=kf157a_${KIND}_${R}_${N}_${SC}; j=$(queued $NAME)
if [ $CHECK = 1 ]; then [ -n "$j" ] && exit 0; over_limit $OUT/attempts.txt $NAME && exit 1; exit 0; fi
[ -n "$j" ] && { echo $j; exit 0; }
over_limit $OUT/attempts.txt $NAME && { echo "STOP: $NAME was submitted 3 times without a result" >&2; exit 1; }
G=$(( (24*(N+R)*(N+R) + 80*R*(N+R))/1073741824 + 16 ))
if   [ "$C157_DRY" = 1 ]; then CPU=4;  T=0-02:00:00
elif [ $N -le 30000 ];    then CPU=16; T=0-12:00:00
elif [ $N -le 60000 ];    then CPU=32; T=1-00:00:00
else                           CPU=64; T=2-00:00:00; fi
if [ "$KIND" = refit ]; then if [ "$C157_DRY" = 1 ]; then T=0-01:00:00; else T=2-00:00:00; fi; fi
[ $G -gt 460 ] && { echo "setting $R $N $SC exceeds the memory cap" >&2; exit 1; }
echo $NAME >> $OUT/attempts.txt
sbatch --parsable -J $NAME -c $CPU --mem=${G}G -t $T ${DEP:+--dependency=$DEP} --export=ALL,C157_MODE=$KIND,C157_RANK=$R,C157_N=$N,C157_SCALE=$SC $S
