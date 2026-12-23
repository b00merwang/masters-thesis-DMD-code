#!/bin/bash
#SBATCH -J kf157a
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157a_%x_%j.out
# One stage of Code 157a. Set C157_MODE (project | eval | choose) and, for eval, C157_RANK, C157_N, C157_SCALE with
# --export; C157_DRY=1 for the dry run. Cores and memory are set per stage by submit157a.sh.
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157a_edmd"
