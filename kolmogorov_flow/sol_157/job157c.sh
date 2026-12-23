#!/bin/bash
# Usage: bash job157c.sh [--check] eval <nodes> 0 | bash job157c.sh [--check] final <seed> <nodes>; prints the job id
# (the id of the job already queued for it, if there is one). --check only tests that it has not been submitted 3
# times already. Memory: two n x n doubles (Gram and a product temporary or the Cholesky factor, n = nodes + 1000),
# the 17 ridge solutions of the whole capped ridge range, the reservoir states of the longest training run (about
# 22,000 saves), plus 16 GiB, at least 32 GiB (the site minimum for 16 cores), at most 470 GiB. Time limits are several
# times the expected time (at most about 14 hours per seed at 160,000 nodes). C157_DRY=1: dry-run folder, small jobs.
C=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157; S=$C/run157c.sbatch; source $C/attempts.sh
CHECK=0; [ "$1" = --check ] && { CHECK=1; shift; }
KIND=$1
if [ "$KIND" = eval ]; then NR=$2; EXP="C157_MODE=eval,C157_NR=$NR"; NAME=kf157c_eval_$NR
else SD=$2; NR=$3; EXP="C157_MODE=final,C157_SEED=$SD"; NAME=kf157c_final_${NR}_s$SD; fi
if [ "$C157_DRY" = 1 ]; then OUT=/scratch/bhwang10/k154/drive_mirror/long_157c_dry; else OUT=/scratch/bhwang10/k154/drive_mirror/long_157c; fi
mkdir -p $OUT; j=$(queued $NAME)
if [ $CHECK = 1 ]; then [ -n "$j" ] && exit 0; over_limit $OUT/attempts.txt $NAME && exit 1; exit 0; fi
[ -n "$j" ] && { echo $j; exit 0; }
over_limit $OUT/attempts.txt $NAME && { echo "STOP: $NAME was submitted 3 times without a result" >&2; exit 1; }
n=$((NR + 1000))
G=$(( (16*n*n + 136000*n + 8*NR*22000)/1073741824 + 16 ))
if   [ "$C157_DRY" = 1 ];  then CPU=4;  T=0-00:30:00
elif [ $NR -le 20000 ];    then CPU=16; T=1-00:00:00
elif [ $NR -le 40000 ];    then CPU=32; T=2-00:00:00
else                            CPU=64; T=4-00:00:00; fi
[ $G -lt $((2*CPU)) ] && G=$((2*CPU))
[ $G -gt 470 ] && G=470
echo $NAME >> $OUT/attempts.txt
sbatch --parsable -J $NAME -c $CPU --mem=${G}G -t $T --export=ALL,$EXP $S
