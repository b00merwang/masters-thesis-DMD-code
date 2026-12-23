#!/bin/bash
#SBATCH -J kf157_xcheck
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0-00:30:00
#SBATCH -o /scratch/bhwang10/k154/log_157_xcheck_%j.out
module load matlab/2026b
cd /scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157
source matlab_retry.sh
run_matlab "disp(version); xcheck157"
