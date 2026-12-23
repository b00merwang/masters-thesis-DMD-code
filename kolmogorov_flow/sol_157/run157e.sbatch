#!/bin/bash
#SBATCH -J kf157e
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 0-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157e_%x_%j.out
# One Code 157e stage (C157_MODE export | forecast | score); cores, memory, time and the GPU are set by submit157e.sh.
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
nvidia-smi -L 2>/dev/null
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157e_test"
