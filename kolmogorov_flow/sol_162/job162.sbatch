#!/bin/bash
#SBATCH -J kf162
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_162_%x_%j.out
# PROTOCOL_162, U-Net and diffusion model. DO=prep: dry run, inputs for all training samples, checks, freeze, then two lanes
# per model (seeds 1-3-5 and 2-4). DO=train KIND=unet|diffusion SEED=n G=gpu type: one 4-hour piece of one network; it
# continues from the last checkpoint, submits the next piece, and at the end the next seed of its lane.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; O=/scratch/bhwang10/k154/drive_mirror/long_162; S=$C/sol_162
cd $C/sol_diffusion; source env.sh; set -e; mkdir -p $O; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
N="python ../sol_162/nets162.py"; T=kf128_trainval.h5; P=$O/kf128_carried.h5
next() { sbatch --parsable -J kf162_$1_s$2 --gres=gpu:$3:1 --export=ALL,DO=train,KIND=$1,SEED=$2,G=$3 $S/job162.sbatch; }
if [ "$DO" = prep ]; then
  D=$O/dry_$SLURM_JOB_ID; mkdir -p $D
  python ../sol_162/physics162.py --data $T --out $D/carried.h5 --dry; $N check - --carried $D/carried.h5 --data $T
  for K in unet diffusion; do $N train $K --carried $D/carried.h5 --smoke --data $T --out $D/$K; done
  $N forecast unet --carried $D/carried.h5 --models $D/unet/model.pt --data $T --run 8 --scores_only --dry --out $D/unet/run8
  $N forecast diffusion --carried $D/carried.h5 --model $D/diffusion/model.pt --data kf_smoke35.h5 --run 35 --steps 3 --seed 2 --members 2 --smoke --out $D/diffusion/run35
  [ -f $P ] || python ../sol_162/physics162.py --data $T --out $P
  $N check - --carried $P --data $T
  F=$O/frozen_code_162.txt; [ -f $F ] || sha256sum ../sol_162/*.py ../sol_159/local_edmd.py train157.py train157h.py data.py model.py forecast157.py forecast157h.py forecast157_resume.py > $F
  sha256sum -c $F; echo "prep done"
  next unet 1 a100; next diffusion 1 a100; next unet 2 h100; next diffusion 2 h100; exit
fi
sha256sum -c $O/frozen_code_162.txt
if [ $KIND = unet ]; then LR=4e-4; else LR=2e-4; fi                                    # the choices of Codes 157h and 157d
R=$O/$KIND/s$SEED; mkdir -p $R; START=$(stat -c %Y $R/checkpoint.pt 2>/dev/null || echo 0)
[ -f $R/model.pt ] || timeout 225m $N train $KIND --carried $P --lr $LR --steps 200000 --seed $SEED --out $R || echo "piece ended with code $?"
if [ ! -f $R/model.pt ]; then
  [ $(stat -c %Y $R/checkpoint.pt 2>/dev/null || echo 0) -gt $START ] || { echo x >> $R/no_progress.txt; [ $(wc -l < $R/no_progress.txt) -lt 3 ] || { echo "STOP: three pieces without progress"; exit 1; }; }
  next $KIND $SEED $G; exit
fi
if [ $KIND = unet ]; then for r in 8 9; do $N forecast unet --carried $P --models $R/model.pt --data $T --run $r --scores_only --out $R/holdout_run$r; done; fi
[ $SEED -ge 4 ] || next $KIND $((SEED + 2)) $G
echo "seed $SEED done"
