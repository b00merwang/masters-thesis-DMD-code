#!/bin/bash
#SBATCH -J kf157_bench
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 64
#SBATCH --mem=200G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157_bench_%j.out
module load matlab/2026b
cd /scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157
source matlab_retry.sh
run_matlab "maxNumCompThreads(64); bench157"
