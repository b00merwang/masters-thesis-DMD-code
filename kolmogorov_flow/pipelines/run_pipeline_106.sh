#!/bin/bash
# Code 106 part 2: generate run 6 (PROTOCOL_106, committed before generation), stop at 5,251 saves, then run Code 106b once.
# Run as: nohup caffeinate -i bash run_pipeline_106.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; MD="$HOME/Documents/MATLAB"
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; RUN="$D/long_run_6"; TARGET=5251; LOG="$D/pipeline_106.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
cnt() { ls "$RUN" | grep -c '^diablo.saved'; }
if [ -e "$RUN" ]; then log "long_run_6 already exists; refusing to overwrite"; exit 1; fi
mkdir -p "$RUN" && cd "$RUN"
cp "$D/long_run_4/diablo_randphase" "$D/long_run_4/input.dat" "$D/long_run_4/input_per.dat" .
cp "$D/diff_ext_run/diablo.saved.0160000" diablo.start
log "run 6 started from Code 62 step 160000"
./diablo_randphase > run.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  if [ "$(cnt)" -ge $TARGET ]; then kill $P; log "stopped run 6 at $(cnt) saves"; break; fi
  sleep 60
done
sleep 20; log "run 6 finished with $(cnt) saves"
# wait for part 1 to have written its setup file (part 2 needs the rho curves)
while [ ! -f "$D/long_106/setup_106.mat" ]; do sleep 60; done
cd "$MD" && "$ML" -batch "kolmogorov_flow_106b_da_run6" > "$D/long_106_run6_console.txt" 2>&1
log "Code 106b exited with status $?"
