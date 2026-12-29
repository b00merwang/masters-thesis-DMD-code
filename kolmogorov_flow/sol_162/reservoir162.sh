#!/bin/bash
# One stage of kolmogorov_flow_162_reservoir.m on Sol: reservoir162.sh run | final <seed> | finish. Sizes that do not fit in a GPU's memory
# are left to a CPU job with 480 GB (reservoir162.sbatch), which this script submits once.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; U=/scratch/bhwang10/k154; O=$U/drive_mirror/long_162/reservoir
source /etc/profile >/dev/null 2>&1; module load matlab/2026b; cd $C; source sol_157/matlab_retry.sh; source sol_157/attempts.sh
sha256sum -c --quiet $O/frozen_code_162_reservoir.txt || exit 1
export C162_MODE=$1 C162_SEED=$2; [ -n "$C162_MAXN" ] || export C162_MAXN=40000
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_162_reservoir" || exit $?
if [ "$1" = run ] && [ -f $O/need_cpu.txt ] && [ -z "$(queued kf162_reservoir)" ]; then env -u C162_MAXN sbatch --export=ALL $C/sol_162/reservoir162.sbatch; fi
