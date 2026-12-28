#!/bin/bash
#SBATCH -J kf161
#SBATCH -p htc
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_161_%x_%j.out
# PROTOCOL_161. DO=dry: checks with 300 saves and a small model (runs without a GPU); DO=fit NAME=<part>-<setting>: one fit; DO=score: test runs 35 and 36
set -e; C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; D=/scratch/bhwang10/k154/drive_mirror; O=$D/long_161; H=$C/sol_diffusion
cd $H; set +e; source env.sh; set -e; cd $C/sol_159; mkdir -p $O; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU'
sha256sum -c $D/long_159/frozen_code_159.txt; S=b-5-3-0-2-64
case $DO in
  dry) O=$O/dry_$SLURM_JOB_ID; mkdir -p $O/parts $O/frozen
    python fit159_resume.py --name $S --seed 1 --out $O/frozen --data $H/kf128_trainval.h5 --dry
    for N in all-$S products-$S products-b-5-3-0.5-2-64 carried-$S; do python ../sol_161/parts161.py --name $N --seed 1 --out $O/parts --data $H/kf128_trainval.h5 --dry; done
    python ../sol_161/score161.py --compare $O/parts/all-${S}_s1.json $O/frozen/${S}_s1.json
    python ../sol_161/score161.py --out $O/parts --data $H/kf128_trainval.h5 --dry ;;
  fit) python ../sol_161/parts161.py --name $NAME --seed 1 --out $O --data $H/kf128_trainval.h5 ;;
  score) [ $(ls $O/*-b-*_s1.json | wc -l) = 4 ] || { echo "STOP: not all four fits are there"; exit 1; }
    python ../sol_161/score161.py --out $O --code159 $D/long_159 --data $H/kf128_test3536.h5 ;;
esac
echo "$DO done"
