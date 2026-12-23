#!/bin/bash
#SBATCH -J kf157_wait
#SBATCH -p htc
#SBATCH -q public
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -t 0-03:50:00
#SBATCH -o /scratch/bhwang10/k154/log_157_wait_%x_%j.out
# Usage: sbatch -J kf157_wait_<x> --export=ALL,WAIT_FILES="<file> ...",SUBMIT=<submit script>,SHA=<sha> wait157.sbatch
# Checks every 10 minutes until every file in WAIT_FILES exists, waits 2 more minutes, then runs bash <submit script>
# <sha> once (the submit script checks the hash). Queues itself again before its time limit, so it can wait for days.
W=/scratch/bhwang10/k154/masters-thesis-DMD/kolmogorov_flow/sol_157/wait157.sbatch
for i in $(seq 1 22); do
  ok=1; for f in $WAIT_FILES; do [ -f "$f" ] || ok=0; done
  if [ $ok = 1 ]; then sleep 120; echo "$(date): present: $WAIT_FILES; running $SUBMIT"; bash "$SUBMIT" "$SHA"; exit $?; fi
  sleep 600
done
sbatch --parsable -J "$SLURM_JOB_NAME" --export=ALL $W && echo "$(date): still waiting for $WAIT_FILES; queued again"
