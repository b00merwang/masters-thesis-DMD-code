#!/bin/bash
#SBATCH -J kf159_choose
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0-00:30:00
#SBATCH -o /scratch/bhwang10/k154/log_159_%x_%j.out
# The Code 159 rule for one kind: sbatch -J kf159a_choose --export=ALL,KIND=a choose159.sbatch
# select159.py lists the fits it still needs; this job submits them and queues itself again once all have ended (afterany: a
# fit that failed is listed and submitted again, at most 3 times, then the chain stops with a message). When the choice is
# made and every seed is fitted, the chosen model is scored on hold-out runs 8 and 9 by the code that will run the test.
# DRY=1: the same chain with small models, 300 saves per run and CPU nodes, in the folder long_159_dry.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; O=/scratch/bhwang10/k154/drive_mirror/long_159; X=""
if [ "$DRY" = 1 ]; then O=${O}_dry; X=" --dry"; fi; export OUT=$O
cd $C/sol_diffusion; source env.sh; cd $C/sol_159; source ../sol_157/attempts.sh; mkdir -p $O; cp select159.py $O/; cd $O
python select159.py $KIND $O || exit 1
[ -f missing159$KIND.txt ] || { sbatch -J kf159${KIND}_final ${DRY:+--gres=none -c 8} --export=ALL,KIND=$KIND,ARGS="$X" $C/sol_159/final159.sbatch; exit; }
AT=$O/attempts159.txt; job() { echo kf159_${1}_s${2}; }
while read N S P T; do
  J=$(job $N $S); [ -n "$(queued $J)" ] || ! over_limit $AT $J || { echo "STOP: $J was submitted 3 times without a result; nothing submitted"; exit 1; }
done < missing159$KIND.txt
W=""
while read N S P T; do
  J=$(job $N $S); j=$(queued $J)
  if [ -z "$j" ]; then
    M=$(python -c "print(int(60 * $T))"); if [ "$DRY" = 1 ]; then L="-p htc -t 40 --gres=none -c 8"; elif [ $M -lt 240 ]; then L="-p htc -t $M"; else L="-p public -t $M"; fi
    j=$(sbatch --parsable $L -J $J --export=ALL,NAME=$N,SEED=$S,ARGS="--passes $P$X" $C/sol_159/fit159.sbatch < /dev/null) || exit 1; echo $J >> $AT
  fi
  W="$W:$j"; echo "$N seed $S: job $j"
done < missing159$KIND.txt
Z=$(sbatch --parsable -J kf159${KIND}_choose --dependency=afterany$W --export=ALL,KIND=$KIND $C/sol_159/choose159.sbatch) && echo "rule again as $Z after$W"
