#!/bin/bash
# Code 107: generate run 7, wait for run 6 and part A, then run Code 107b once.
# Run as: nohup caffeinate -i bash run_pipeline_107.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; MD="$HOME/Documents/MATLAB"
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; RUN="$D/long_run_7"; TARGET=5251; LOG="$D/pipeline_107.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cnt() { ls "$1" | grep -c '^diablo.saved'; }
if [ -e "$RUN" ]; then log "long_run_7 already exists; refusing to overwrite"; exit 1; fi
mkdir -p "$RUN" && cd "$RUN"
cp "$D/long_run_4/diablo_randphase" "$D/long_run_4/input.dat" "$D/long_run_4/input_per.dat" .
cp "$D/diff_ext_run/diablo.saved.0180000" diablo.start
log "run 7 started from Code 62 step 180000"
./diablo_randphase > run.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(cnt $RUN)" -ge $TARGET ]; then kill $P; log "stopped run 7 at $(cnt $RUN) saves"; break; fi
  sleep 60
done
sleep 20; log "run 7 finished with $(cnt $RUN) saves"
while ! grep -q "run 6 finished" "$D/pipeline_106.log" 2>/dev/null; do sleep 60; done
while [ ! -f "$D/long_107/partA_results.mat" ]; do sleep 60; done
log "run 6 and part A ready; starting Code 107b"
cd "$MD" && "$ML" -batch "kolmogorov_flow_107b_da_final" > "$D/long_107_final_console.txt" 2>&1
log "Code 107b exited with status $?"
