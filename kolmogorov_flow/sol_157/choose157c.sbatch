#!/bin/bash
#SBATCH -J kf157c_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 0-06:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157c_%x_%j.out
# Code 157c rule stage; runs the evaluations or final seeds it lists in missing.txt in parallel and queues itself again
# once they have all ended (afterany: a job that failed is listed again and resubmitted, at most 3 submissions in all,
# then the chain stops with a message). C157_DRY passes through to every job.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; JS=$C/sol_157/job157c.sh
if [ "$C157_DRY" = 1 ]; then OUT=$U/drive_mirror/long_157c_dry; else OUT=$U/drive_mirror/long_157c; fi; MF=$OUT/missing.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157c_reservoir" || exit 1
if [ -f $MF ]; then
  while read KIND A B; do bash $JS --check $KIND $A $B < /dev/null || { echo "STOP: $KIND $A $B was submitted 3 times without a result; nothing submitted"; exit 1; }; done < $MF
  J=""
  while read KIND A B; do j=$(bash $JS $KIND $A $B < /dev/null) || exit 1; J="$J:$j"; echo "$KIND $A $B: job $j"; done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterany$J --export=ALL,C157_MODE=choose $C/sol_157/choose157c.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
fi
