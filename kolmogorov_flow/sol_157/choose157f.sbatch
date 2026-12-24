#!/bin/bash
#SBATCH -J kf157f_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 0-03:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157f_%x_%j.out
# Code 157f (FNO at 128 x 128) rule stage (CPU only; it reads the saved results and re-scores the final seed-1 network). If networks are
# missing, MATLAB lists them in missing.txt; this wrapper trains them all in parallel (one GPU job each) and queues
# itself again once they have all ended (afterany: a network whose job failed is listed again and resubmitted, resuming
# from its checkpoint, at most 3 submissions in all, then the chain stops with a message). C157_DRY passes through.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; JS=$C/sol_157/train157f.sh
if [ "$C157_DRY" = 1 ]; then OUT=$U/drive_mirror/long_157f_dry; else OUT=$U/drive_mirror/long_157f; fi; MF=$OUT/missing.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157f_fno128" || exit 1
if [ -f $MF ]; then
  while read M W P SD; do bash $JS --check $M $W $P $SD < /dev/null || { echo "STOP: network m$M w$W p$P s$SD was submitted 3 times without a result; nothing submitted"; exit 1; }; done < $MF
  J=""
  while read M W P SD; do j=$(bash $JS $M $W $P $SD < /dev/null) || exit 1; J="$J:$j"; echo "network m$M w$W p$P s$SD: job $j"; done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterany$J --export=ALL,C157_MODE=choose $C/sol_157/choose157f.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
fi
