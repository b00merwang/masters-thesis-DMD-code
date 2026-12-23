#!/bin/bash
#SBATCH -J kf157a_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 64
#SBATCH --mem=460G
#SBATCH -t 2-00:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157a_%x_%j.out
# Code 157a stage 3 (the rule). If a grid extension needs settings that have no eval file yet, MATLAB lists them in
# missing.txt and stops; this wrapper then submits one eval job per missing setting (in parallel) and queues itself
# again after them, so extensions run in parallel instead of one after another inside this job.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow; OUT=$U/drive_mirror/long_157a; MF=$OUT/missing.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157a_edmd" || exit 1
if [ -f $MF ]; then
  J=""
  while read R N SC; do
    j=$(bash $C/sol_157/eval157a.sh $R $N $SC) || exit 1; J="$J:$j"; echo "submitted eval $R $N $SC as $j"
  done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterok$J --export=ALL,C157_MODE=choose $C/sol_157/choose157a.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
fi
