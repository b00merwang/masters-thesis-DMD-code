#!/bin/bash
# Usage: bash train157b.sh <modes> <width> <passes> <seed> [extra sbatch options]; prints the job id. 36-hour limit for at
# most 24 hours of training (longer settings are refused by the code before training), checkpoint every 30 minutes.
M=$1; W=$2; P=$3; SD=$4; shift 4; S=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157/run157b.sbatch
sbatch --parsable -J kf157b_m${M}_w${W}_p${P}_s${SD} -t 1-12:00:00 "$@" --export=ALL,C157_MODE=train,C157_M=$M,C157_W=$W,C157_P=$P,C157_SEED=$SD $S
