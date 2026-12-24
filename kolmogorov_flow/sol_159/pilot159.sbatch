#!/bin/bash
#SBATCH -J kf159p
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_159p_%x_%j.out
# Code 159 pilot, one set of rungs per job: sbatch pilot159.sbatch <set> [--dry]
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh; set -e
nvidia-smi -L
P=${PILOT:-/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_159}; O=/scratch/bhwang10/k154/drive_mirror/long_159p; mkdir -p $O
python $P/pilot159.py --set $1 --out $O/pilot_$1${2:+_dry}.json --check /scratch/bhwang10/k154/drive_mirror/kf128_runs3and4.h5 $2
