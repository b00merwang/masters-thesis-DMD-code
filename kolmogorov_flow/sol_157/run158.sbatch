#!/bin/bash
#SBATCH -J kf158_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 0-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_158_%x_%j.out
# Code 158 stage 1 (random features at the learned dictionary's sizes, hold-out only).
# Real run: sbatch run158.sbatch   Dry run: sbatch --export=ALL,C158_DRY=1 -t 0-00:30:00 run158.sbatch
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
export C158_MODE=choose
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_158_equal_size"
