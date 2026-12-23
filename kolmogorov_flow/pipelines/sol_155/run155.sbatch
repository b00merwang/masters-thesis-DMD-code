#!/bin/bash
#SBATCH -J kf155_esn
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 2-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_155_%j.out
# Real run: sbatch run155.sbatch   Dry run: sbatch --export=ALL,C155_DRY=1 -t 0-02:00:00 run155.sbatch
U=/scratch/bhwang10/k154
module load matlab/2026b
cd $U/masters-thesis-DMD/kolmogorov_flow
matlab -batch "userpath('$U'); maxNumCompThreads(16); disp(version); kolmogorov_flow_155_reservoir"
