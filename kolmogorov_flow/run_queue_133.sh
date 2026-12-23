#!/bin/bash
cd "$HOME/Documents/MATLAB" || exit 1
while kill -0 69949 2>/dev/null; do sleep 120; done
if grep -q "Code 129 finished" log_129.txt; then echo "$(date '+%F %T') Code 133 starting" >> drive_mirror/pipeline_128.log; /Applications/MATLAB_R2026b.app/bin/matlab -batch kolmogorov_flow_133_more_modes > log_133.txt 2>&1; echo "$(date '+%F %T') Code 133 exited" >> drive_mirror/pipeline_128.log; fi
