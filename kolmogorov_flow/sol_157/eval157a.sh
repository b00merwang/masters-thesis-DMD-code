#!/bin/bash
# Usage: bash eval157a.sh <rank> <N> <scale>; prints the job id. Memory: three n x n doubles (Gram, a product
# temporary or the Cholesky factor, n = N + rank) plus the ten ridge solutions (10 x rank x n doubles) plus 16 GiB;
# time about 2 times the estimate.
R=$1; N=$2; SC=$3; S=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157/run157a.sbatch
G=$(( (24*(N+R)*(N+R) + 80*R*(N+R))/1073741824 + 16 ))
if   [ $N -le 30000 ];  then CPU=16; T=0-12:00:00
elif [ $N -le 60000 ];  then CPU=32; T=1-00:00:00
else                         CPU=64; T=2-00:00:00; fi
[ $G -gt 460 ] && { echo "setting $R $N $SC exceeds the memory cap" >&2; exit 1; }
sbatch --parsable -J kf157a_eval_${R}_${N}_${SC} -c $CPU --mem=${G}G -t $T --export=ALL,C157_MODE=eval,C157_RANK=$R,C157_N=$N,C157_SCALE=$SC $S
