#!/bin/bash
#SBATCH -J kf157a_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-02:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157a_%x_%j.out
# Code 157a rule stage (light: it reads the saved evaluations only). Settings it still needs are listed in missing.txt:
# this wrapper submits one eval job per setting, all in parallel, and queues itself again once they have all ended
# (afterany: a setting whose job failed is listed again and resubmitted, at most 3 submissions in all, then the chain
# stops with a message). Once the choice is settled (refit.txt), it submits the refit job, sized for the chosen
# setting. C157_DRY passes through to every job.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; JS=$C/sol_157/job157a.sh
if [ "$C157_DRY" = 1 ]; then OUT=$U/drive_mirror/long_157a_dry; else OUT=$U/drive_mirror/long_157a; fi; MF=$OUT/missing.txt; RF=$OUT/refit.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157a_edmd" || exit 1
if [ -f $MF ]; then
  while read R N SC; do bash $JS --check eval $R $N $SC < /dev/null || { echo "STOP: eval $R $N $SC was submitted 3 times without a result; nothing submitted"; exit 1; }; done < $MF
  J=""
  while read R N SC; do j=$(bash $JS eval $R $N $SC < /dev/null) || exit 1; J="$J:$j"; echo "eval rank $R, N $N, scale $SC: job $j"; done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterany$J --export=ALL,C157_MODE=choose $C/sol_157/choose157a.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
elif [ -f $RF ]; then
  read R N SC < $RF; j=$(bash $JS refit $R $N $SC < /dev/null) || exit 1; mv $RF $OUT/refit_$(date +%Y%m%d_%H%M%S).txt
  echo "refit of rank $R, N $N, scale $SC: job $j"
fi
