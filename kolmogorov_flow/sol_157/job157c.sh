#!/bin/bash
# Usage: bash job157c.sh eval <nodes> | bash job157c.sh final <seed> <nodes>; prints the job id.
# Memory: two n x n doubles (Gram and a product temporary or the Cholesky factor, n = nodes + 1000), ten ridge
# solutions, the reservoir states of the longest run, plus 16 GiB. Time: from the measured speeds, with a 2x margin.
S=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157/run157c.sbatch
KIND=$1
if [ "$KIND" = eval ]; then NR=$2; EXP="C157_MODE=eval,C157_NR=$NR"; NAME=kf157c_eval_$NR
else SD=$2; NR=$3; EXP="C157_MODE=final,C157_SEED=$SD"; NAME=kf157c_final_s$SD; fi
n=$((NR + 1000))
G=$(( (16*n*n + 80*1000*n + 8*NR*10000)/1073741824 + 16 ))
if   [ $NR -le 20000 ]; then CPU=16; T=1-00:00:00
elif [ $NR -le 40000 ]; then CPU=32; T=2-00:00:00
else                         CPU=64; T=4-00:00:00; fi
[ $G -gt 470 ] && G=470
sbatch --parsable -J $NAME -c $CPU --mem=${G}G -t $T --export=ALL,$EXP $S
