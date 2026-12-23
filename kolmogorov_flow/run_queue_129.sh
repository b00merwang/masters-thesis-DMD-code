#!/bin/bash
# Queue for Code 129: wait for the runs 8-11 solvers (PIDs given as arguments), then the dry run, then the real run
# only if the dry run finished. Run as: nohup caffeinate -i bash run_queue_129.sh PID1 PID2 ... > /dev/null 2>&1 &
cd "$HOME/Documents/MATLAB" || exit 1
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; LOG="$HOME/Documents/MATLAB/drive_mirror/pipeline_128.log"
for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 120; done; done
echo "$(date '+%F %T') solvers done; Code 129 dry run starting" >> "$LOG"
C129_DRY=1 "$ML" -batch kolmogorov_flow_129_final_comparison > log_129_dry.txt 2>&1
if grep -q "Code 129 finished" log_129_dry.txt; then
  echo "$(date '+%F %T') dry run finished; Code 129 real run starting" >> "$LOG"
  "$ML" -batch kolmogorov_flow_129_final_comparison > log_129.txt 2>&1
  echo "$(date '+%F %T') Code 129 real run exited" >> "$LOG"
else
  echo "dry run failed; real run not started" > log_129.txt
  echo "$(date '+%F %T') dry run FAILED; real run not started" >> "$LOG"
fi
