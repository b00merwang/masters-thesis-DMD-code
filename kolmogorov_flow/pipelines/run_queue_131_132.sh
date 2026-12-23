#!/bin/bash
# After Code 129 (PID as argument): Code 131, then Code 132, one at a time.
cd "$HOME/Documents/MATLAB" || exit 1
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; LOG="$HOME/Documents/MATLAB/drive_mirror/pipeline_128.log"
while kill -0 "$1" 2>/dev/null; do sleep 120; done
if ! grep -q "Code 129 finished" log_129.txt; then echo "$(date '+%F %T') Code 129 did not finish; 131/132 not started" >> "$LOG"; exit 1; fi
echo "$(date '+%F %T') Code 131 starting" >> "$LOG"; "$ML" -batch kolmogorov_flow_131_data_scaling > log_131.txt 2>&1
echo "$(date '+%F %T') Code 132 starting" >> "$LOG"; "$ML" -batch kolmogorov_flow_132_twin_run8 > log_132.txt 2>&1
echo "$(date '+%F %T') queue finished" >> "$LOG"
