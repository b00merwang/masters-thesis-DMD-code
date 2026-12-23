#!/bin/bash
#SBATCH -J kf154_fno
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 3-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_154_%j.out
U=/scratch/bhwang10/k154
module load matlab
cd $U/masters-thesis-DMD/kolmogorov_flow
matlab -batch "userpath('$U'); maxNumCompThreads(16); disp(version); kolmogorov_flow_154_fno"
