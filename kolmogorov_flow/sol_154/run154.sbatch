#!/bin/bash
#SBATCH -J kf154_fno
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 1-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_154_%j.out
# Real run: sbatch run154.sbatch   Dry run: sbatch --export=ALL,C154_DRY=1 -t 0-02:00:00 run154.sbatch
U=/scratch/bhwang10/k154
module load matlab/2026b
nvidia-smi -L
cd $U/masters-thesis-DMD/kolmogorov_flow
matlab -batch "userpath('$U'); maxNumCompThreads(8); disp(version); g = gpuDevice; disp(g.Name); clear g; kolmogorov_flow_154_fno"
