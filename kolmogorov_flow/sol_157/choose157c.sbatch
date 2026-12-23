#!/bin/bash
#SBATCH -J kf157c_choose
#SBATCH -p public
#SBATCH -q public
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 0-06:00:00
#SBATCH -o /scratch/bhwang10/k154/log_157c_%x_%j.out
# Code 157c rule stage; runs the evaluations or final seeds it lists in missing.txt in parallel and queues itself again.
U=/scratch/bhwang10/k154; C=$U/masters-thesis-DMD/kolmogorov_flow
if [ "$C157_DRY" = 1 ]; then OUT=$U/drive_mirror/long_157c_dry; else OUT=$U/drive_mirror/long_157c; fi; MF=$OUT/missing.txt
module load matlab/2026b
cd $C
source $C/sol_157/matlab_retry.sh
run_matlab "userpath('$U'); maxNumCompThreads(str2double(getenv('SLURM_CPUS_PER_TASK'))); disp(version); kolmogorov_flow_157c_reservoir" || exit 1
if [ -f $MF ]; then
  J=""
  while read KIND A B; do
    if [ "$KIND" = eval ]; then j=$(bash $C/sol_157/job157c.sh eval $A) || exit 1
    else j=$(bash $C/sol_157/job157c.sh final $A $B) || exit 1; fi
    J="$J:$j"; echo "submitted $KIND $A $B as $j"
  done < $MF
  mv $MF $OUT/missing_$(date +%Y%m%d_%H%M%S).txt
  Z=$(sbatch --parsable --dependency=afterok$J --export=ALL,C157_MODE=choose $C/sol_157/choose157c.sbatch) || exit 1
  echo "rule rerun queued as $Z after$J"
fi
