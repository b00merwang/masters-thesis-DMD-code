#!/bin/bash
#SBATCH -J kf159
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 0-12:00:00
#SBATCH -o /scratch/bhwang10/k154/log_159_%x_%j.out
# One setting of Code 159 on one A100: sbatch -J kf159_<name>_s1 --export=ALL,NAME=<name>,SEED=1 fit159.sbatch
# fit159_resume.py runs fit159.py so that a stopped job goes on after its last finished pass.
# Other uses: CMD="python check159.py" runs a command in the same environment; ARGS passes extra options to fit159.py.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; O=${OUT:-/scratch/bhwang10/k154/drive_mirror/long_159}
cd $C/sol_diffusion; source env.sh; cd $C/sol_159; D=$C/sol_diffusion/kf128_trainval.h5
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "$CMD" ] && { $CMD; exit; }
if [[ "$ARGS" != *--dry* ]]; then             # no hold-out score without the frozen code (jobs may be queued before the freeze)
  for i in $(seq 90); do [ -f $O/frozen_code_159.txt ] && break; sleep 60; done
  sha256sum -c $O/frozen_code_159.txt || { echo "STOP: the code differs from the frozen one"; exit 1; }
fi
python fit159_resume.py --name $NAME --seed ${SEED:-1} --out $O --data $D $ARGS
