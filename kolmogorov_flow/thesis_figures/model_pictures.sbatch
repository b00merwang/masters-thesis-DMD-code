#!/bin/bash
#SBATCH -J kf_pictures
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 0-03:00:00
#SBATCH -o /scratch/bhwang10/k154/log_pictures_%j.out
# Data of the pictures of all models (CPU only): the networks in Python, then the MATLAB models.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; U=/scratch/bhwang10/k154; O=$U/pictures; mkdir -p $O
cd $C/sol_diffusion
if [ "$DO" = nets ]; then source env.sh; python ../thesis_figures/model_pictures_nets.py $U/snap_picture.h5 $O/nets.h5; exit; fi
module load matlab/2026b; cd $C; source sol_157/matlab_retry.sh; export PIC_IN=$O/nets.h5 PIC_OUT=$O/matlab.h5
until [ -f $O/index.h5 ]; do sleep 20; done; export PIC_IN=$O/index.h5
run_matlab "disp(version); userpath('$U'); maxNumCompThreads(16); cd thesis_figures; model_pictures_157"
