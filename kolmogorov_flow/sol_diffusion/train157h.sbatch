#!/bin/bash
#SBATCH -J kf157h
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -o /scratch/bhwang10/k154/log_157h_%x_%j.out
# One network of Code 157h: trained, then scored on hold-out runs 8 and 9. Submitted by choose157h.sbatch with
# --export=ALL,LR=2e-4,STEPS=200000,SEED=1 and a time limit (about 0.33 s per training step). A resubmitted job resumes from the
# last checkpoint (every 5,000 steps). It runs only with the frozen code. DRY=1: a tiny network on a CPU node.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh; set -e
[ "$DRY" = 1 ] || sha256sum -c runs157h/frozen_code_157h.txt
OUT=$(python -c "from select157h import folder; print(folder('$LR', $STEPS, $SEED))"); mkdir -p $OUT
[ -f $OUT/model.pt ] || python train157h.py --lr $LR --steps $STEPS --seed $SEED --out $OUT ${DRY:+--smoke}
for R in 8 9; do python forecast157h.py --models $OUT/model.pt --data kf128_trainval.h5 --run $R --scores_only --out $OUT/holdout_run$R ${DRY:+--dry}; done
