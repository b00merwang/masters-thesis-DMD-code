#!/bin/bash
#SBATCH -J kf162_work
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%j.out
# PROTOCOL_162, U-Net and diffusion model. DO=prep: dry run, inputs for all training samples, checks, freeze, then the first
# jobs. DO=work: one GPU job that works on one network after the other (worker162.py).
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; O=/scratch/bhwang10/k154/drive_mirror/long_162
cd $C/sol_diffusion; source env.sh; set -e; mkdir -p $O; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
N="python ../sol_162/nets162.py"; T=kf128_trainval.h5; P=$O/kf128_carried.h5; F=$O/frozen_code_162.txt
if [ "$DO" = work ]; then sha256sum -c --quiet $F; python ../sol_162/worker162.py; exit; fi
D=$O/dry_$SLURM_JOB_ID; mkdir -p $D
python ../sol_162/physics162.py --data $T --out $D/carried.h5 --dry; $N check - --carried $D/carried.h5 --data $T
for K in unet diffusion; do $N train $K --carried $D/carried.h5 --smoke --data $T --out $D/$K; done
$N forecast unet --carried $D/carried.h5 --models $D/unet/model.pt --data $T --run 8 --scores_only --dry --out $D/unet/run8
$N select diffusion --carried $D/carried.h5 --model $D/diffusion/model.pt --data $T --split holdout --steps 3 --nsub 4 --members 2 --out $D/diffusion/select.json
$N forecast diffusion --carried $D/carried.h5 --model $D/diffusion/model.pt --data kf_smoke35.h5 --run 35 --steps 3 --seed 2 --members 2 --smoke --out $D/diffusion/run35
[ -f $P ] || python ../sol_162/physics162.py --data $T --out $P
$N check - --carried $P --data $T
[ -f $F ] || sha256sum ../sol_162/*.py ../sol_159/local_edmd.py select157.py train157.py train157h.py data.py model.py forecast.py forecast157.py forecast157h.py forecast157_resume.py > $F
sha256sum -c $F; echo "prep done"
for G in h100 a100 h100 a100; do sbatch --parsable --gres=gpu:$G:1 --export=ALL,DO=work,GPU=$G $C/sol_162/job162.sbatch; done
