#!/bin/bash
#SBATCH -J kf157g
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 1-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157g_%x_%j.out
# One Code 157g stage (C157_MODE prep | train | choose, with C157_M, C157_W, C157_P, C157_SEED for train).
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
nvidia-smi -L 2>/dev/null
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157g_fno128_two"
