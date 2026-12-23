#!/bin/bash
#SBATCH -J kf157b_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-06:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157b_%x_%j.out
# Code 157b rule stage. If networks are missing, MATLAB lists them in missing.txt; this wrapper trains them all in
# parallel (one GPU job each) and queues itself again after them. C157_DRY passes through to every job.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow
if [ "$C157_DRY" = 1 ]; then OUT=$U/drive_mirror/long_157b_dry; else OUT=$U/drive_mirror/long_157b; fi; MF=$OUT/missing.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157b_fno" || exit 1
if [ -f $MF ]; then
  J=""
  while read M W P SD; do
    j=$(bash $C/sol_157/train157b.sh $M $W $P $SD) || exit 1; J="$J:$j"; echo "submitted training m$M w$W p$P s$SD as $j"
  done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterok$J --export=ALL,C157_MODE=choose $C/sol_157/choose157b.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
fi
