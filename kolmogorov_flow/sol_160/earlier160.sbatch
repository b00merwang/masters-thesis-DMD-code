#!/bin/bash
#SBATCH -J kf160_earlier
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 0-04:00:00
#SBATCH -o /scratch/bhwang10/k154/log_160_%x_%j.out
# Code 160d: eight earlier models of table B. STAGES: any of fit, score, timecpu, timegpu (needs --gres=gpu:1), one after the other; stops at the
# first that fails. DRY=1: score on hold-out runs 8 and 9 instead of the test runs.
C=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; U=/scratch/bhwang10/k154; export C160_DRY=$DRY; module load matlab/2026b; cd $C; source $C/sol_157/matlab_retry.sh; lscpu | grep "Model name"
for S in ${STAGES:-fit score}; do
  echo "=== $S $(date '+%I:%M %p')"; export C160_MODE=${S%%[cg]pu}; export C160_DEV=${S#time}
  run_matlab "userpath('$U'); addpath('$C'); maxNumCompThreads(8); disp(version); kolmogorov_flow_160d_earlier_models" || { echo "=== $S failed"; exit 1; }
done
echo "=== end $(date '+%I:%M %p')"
