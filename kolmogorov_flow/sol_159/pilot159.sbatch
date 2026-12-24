#!/bin/bash
#SBATCH -J kf159p
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_159p_%x_%j.out
# Code 159 pilot. One or more sets per job: sbatch pilot159.sbatch "products refine" [--dry]
# Sets: base base2 random products refine advected refit data transport carry deeprandom (pilot159.py), nets ablate ablate_pos ablate_two unet_direct unet_noise (diag159.py);
# a set name ending in @128 runs on the 128 x 128 grid. Without a GPU in the job the same code runs on the CPU.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
P=${PILOT:-/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_159}; O=/scratch/bhwang10/k154/drive_mirror/long_159p; C=/scratch/bhwang10/k154/drive_mirror/kf128_runs3and4.h5; mkdir -p $O; rc=0
for s in $1; do
  n=64; case $s in *@128) n=128;; esac; t=${s%@*}; f=${s/@/_}${2:+_dry}
  case $t in
    nets|ablate*|unet_*) python $P/diag159.py --part $t --out $O/diag_$f.json --check $C --diff $PWD $2 || rc=1 ;;
    *) P159_N=$n python $P/pilot159.py --set $t --out $O/pilot_$f.json --check $C $2 || rc=1 ;;
  esac
done
exit $rc
