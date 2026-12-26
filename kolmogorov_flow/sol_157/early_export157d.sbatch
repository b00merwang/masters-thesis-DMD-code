#!/bin/bash
#SBATCH -J kf157d_export
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-03:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157d_%x_%j.out
# kolmogorov_flow_157d_early_export.m (no GPU); C157_DRY=1 for the check on hold-out runs 8 and 9
U=/scratch/bhwang10/k154; P=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow
module load matlab/2026b
cd $P; source sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(8); disp(version); kolmogorov_flow_157d_early_export"
