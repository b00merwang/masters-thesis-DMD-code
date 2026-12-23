#!/bin/bash
#SBATCH -J kf157d_choose
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/choose157d_%j.out
# Code 157d rule stage: select157.py lists the training and selection jobs it still needs; this wrapper submits them
# (each selection after its network's training) and queues itself again after all of them.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
python select157.py || exit 1
if [ -f missing157d.txt ]; then
  J=""; declare -A TR
  while read KIND TAG K X; do
    if [ "$KIND" = train ]; then
      j=$(sbatch --parsable -J kf157d_train_lr${TAG}_${K}_s${X} --export=ALL,LR=$TAG,STEPS=$K,SEED=$X train157.sbatch) || exit 1; TR["${TAG}_${K}_${X}"]=$j
    else
      DEP=""; t=${TR["${TAG}_${K}_1"]}; [ -n "$t" ] && DEP="--dependency=afterok:$t"
      j=$(sbatch --parsable $DEP -J kf157d_select_lr${TAG}_${K}_st${X} --export=ALL,TAG=$TAG,K=$K,ST=$X select157.sbatch) || exit 1
    fi
    J="$J:$j"; echo "submitted $KIND $TAG $K $X as $j"
  done < missing157d.txt
  mv missing157d.txt missing157d_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterok$J choose157d.sbatch) || exit 1; echo "rule rerun queued as $Z after$J"
fi
