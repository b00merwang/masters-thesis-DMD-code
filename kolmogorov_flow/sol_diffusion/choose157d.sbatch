#!/bin/bash
#SBATCH -J kf157d_choose
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0-01:00:00
#SBATCH -o logs/choose157d_%j.out
# Code 157d rule stage: select157.py lists the training and selection jobs it still needs; this wrapper submits them
# (each selection once its network's training has ended) and queues itself again once all of them have ended
# (afterany: a job that failed is listed again and resubmitted, a training resuming from its checkpoint; at most 3
# submissions of any job, then the chain stops with a message). A job already queued under the same name is reused.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
source ../sol_157/attempts.sh
AT=attempts157d.txt
python select157.py || exit 1
if [ -f missing157d.txt ]; then
  name() { if [ "$1" = train ]; then echo kf157d_train_lr${2}_${3}_s${4}; else echo kf157d_select_lr${2}_${3}_st${4}; fi; }
  while read KIND TAG K X; do
    N=$(name $KIND $TAG $K $X); [ -n "$(queued $N)" ] && continue
    over_limit $AT $N && { echo "STOP: $N was submitted 3 times without a result; nothing submitted"; exit 1; }
  done < missing157d.txt
  J=""; declare -A TR
  while read KIND TAG K X; do
    N=$(name $KIND $TAG $K $X); j=$(queued $N)
    if [ -z "$j" ]; then
      if [ "$KIND" = train ]; then
        j=$(sbatch --parsable -J $N --export=ALL,LR=$TAG,STEPS=$K,SEED=$X train157.sbatch < /dev/null) || exit 1
      else
        DEP=""; t=${TR["${TAG}_${K}_1"]}; [ -n "$t" ] && DEP="--dependency=afterany:$t"
        j=$(sbatch --parsable $DEP -J $N --export=ALL,TAG=$TAG,K=$K,ST=$X select157.sbatch < /dev/null) || exit 1
      fi
      echo $N >> $AT
    fi
    [ "$KIND" = train ] && TR["${TAG}_${K}_${X}"]=$j
    J="$J:$j"; echo "$KIND $TAG $K $X: job $j"
  done < missing157d.txt
  mv missing157d.txt missing157d_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterany$J choose157d.sbatch) || exit 1; echo "rule rerun queued as $Z after$J"
fi
