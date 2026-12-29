#!/bin/bash
# One stage of kolmogorov_flow_162_fno.m on Sol: fno162.sh prep | choose | train <modes> <width> <passes> <seed>
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; U=/scratch/bhwang10/k154; O=$U/drive_mirror/long_162/fno
source /etc/profile >/dev/null 2>&1; module load matlab/2026b; cd $C; source sol_157/matlab_retry.sh
export C157_MODE=$1 C157_M=$2 C157_W=$3 C157_P=$4 C157_SEED=$5
if [ "$C157_DRY" != 1 ] && [ "$1" != prep ]; then sha256sum -c --quiet $O/frozen_code_162_fno.txt || exit 1; fi
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_162_fno"
