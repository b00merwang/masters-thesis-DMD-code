#!/bin/bash
#SBATCH -J kf157_bench
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 0-01:30:00
#SBATCH -o /scratch/bhwang10/k154/log_157_bench_%j.out
module load matlab/2026b
cd /scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157
source matlab_retry.sh
run_matlab "disp(version); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); bench157"
