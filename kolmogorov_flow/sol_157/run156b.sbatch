#!/bin/bash
#SBATCH -J kf156b
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_156b_%x_%j.out
# Code 156b: Code 157's final models on run 34 next to the diffusion model. Dry run: sbatch --export=ALL,C156B_DRY=1 run156b.sbatch
# The FNOs need a GPU (sbatch --gres=gpu:1 ...); without one they are skipped and added by a later run.
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
run_matlab "disp(version); userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); kolmogorov_flow_156b_run34"
