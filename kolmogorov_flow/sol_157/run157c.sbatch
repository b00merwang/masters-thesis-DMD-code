#!/bin/bash
#SBATCH -J kf157c
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157c_%x_%j.out
# One Code 157c stage (C157_MODE eval | final | choose, with C157_NR or C157_SEED); cores, memory and time are set by
# job157c.sh from the reservoir size.
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
source sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157c_reservoir"
