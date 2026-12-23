#!/bin/bash
# Code 100: generate run 5 (PROTOCOL_100, committed before generation), stop at 5,251 saves, then run Code 100 once.
# Run as: nohup caffeinate -i bash run_pipeline_100.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; REPO="$HOME/Documents/MATLAB/masters-thesis-DMD/kolmogorov_flow"
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; RUN="$D/long_run_5"; TARGET=5251; LOG="$D/pipeline_100.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cnt() { ls "$RUN" | grep -c '^diablo.saved'; }
if [ -e "$RUN" ]; then log "long_run_5 already exists; refusing to overwrite"; exit 1; fi
mkdir -p "$RUN" && cd "$RUN"
cp "$D/long_run_4/diablo_randphase" "$D/long_run_4/input.dat" "$D/long_run_4/input_per.dat" .
cp "$D/diff_ext_run/diablo.saved.0170000" diablo.start
log "run 5 started from Code 62 step 170000"
./diablo_randphase > run.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(cnt)" -ge $TARGET ]; then kill $P; log "stopped run 5 at $(cnt) saves"; break; fi
  sleep 60
done
sleep 20; log "run 5 finished with $(cnt) saves"
cd "$REPO" && "$ML" -batch "run('kolmogorov_flow_100_run5_final_test.m')" > "$D/long_100_console.txt" 2>&1
log "Code 100 exited with status $?"
