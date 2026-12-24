#!/bin/bash
#SBATCH -J kf157h_choose
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0-00:20:00
#SBATCH -o /scratch/bhwang10/k154/log_157h_%x_%j.out
# The Code 157h rule: select157h.py lists the networks it still needs; this job submits them and queues itself again once all
# have ended (afterany: a network that failed is listed and submitted again, at most 3 times, then the chain stops with a
# message). When the choice is made and its 5 seeds are trained, their mean forecast is scored on hold-out runs 8 and 9.
# DRY=1: the same chain with tiny networks on CPU nodes, in the folder runs157h_dry.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh; source ../sol_157/attempts.sh
D=runs157h; X=""; if [ "$DRY" = 1 ]; then D=runs157h_dry; X=_dry; fi
mkdir -p $D; python select157h.py || exit 1
if [ -f $D/choice157h.json ]; then FINAL=1 RUN="8 9" sbatch -J kf157h_final$X --export=ALL ${DRY:+--gres=none} test157h.sbatch; exit; fi
job() { echo kf157h_lr${1}_${2}_s${3}$X; }
while read LR K S; do
  N=$(job $LR $K $S); [ -n "$(queued $N)" ] || ! over_limit $D/attempts.txt $N || { echo "STOP: $N was submitted 3 times without a result; nothing submitted"; exit 1; }
done < $D/missing157h.txt
W=""
while read LR K S; do
  N=$(job $LR $K $S); j=$(queued $N)
  if [ -z "$j" ]; then
    M=$((K * 418 / 60000 + 30)); P="-p public"; [ $M -lt 240 ] && P="-p htc"                     # minutes: 1.25 x 0.334 s per step
    [ "$DRY" = 1 ] && { M=30; P="-p htc --gres=none"; }
    j=$(sbatch --parsable $P -t $M -J $N --export=ALL,LR=$LR,STEPS=$K,SEED=$S train157h.sbatch < /dev/null) || exit 1; echo $N >> $D/attempts.txt
  fi
  W="$W:$j"; echo "lr $LR, $K steps, seed $S: job $j"
done < $D/missing157h.txt
Z=$(sbatch --parsable -J kf157h_choose$X --dependency=afterany$W --export=ALL choose157h.sbatch) && echo "rule again as $Z after$W"
