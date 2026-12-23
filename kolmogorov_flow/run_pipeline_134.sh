#!/bin/bash
# Code 134: generate runs 12-16 in parallel (PROTOCOL_134, committed before generation).
# Run as: nohup caffeinate -i bash run_pipeline_128.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; LOG="$D/pipeline_134.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
one() {
  local id=$1 start=$2 target=$3 run="$D/long_run_$1"
  if [ -e "$run" ]; then log "long_run_$id already exists; refusing to overwrite"; return 1; fi
  mkdir -p "$run" && cd "$run" || return 1
  cp "$D/long_run_4/diablo_randphase" "$D/long_run_4/input.dat" "$D/long_run_4/input_per.dat" .
  cp "$D/diff_ext_run/diablo.saved.$(printf '%07d' $start)" diablo.start || { log "run $id: start file missing"; return 1; }
  log "run $id started from Code 62 step $start (target $target saves)"
  ./diablo_randphase > run.log 2>&1 &
  local p=$!
  while kill -0 $p 2>/dev/null; do
    if [ "$(ls "$run" | grep -c '^diablo.saved')" -ge $target ]; then kill $p; log "stopped run $id at target"; break; fi
    sleep 60
  done
  sleep 20; log "run $id finished with $(ls "$run" | grep -c '^diablo.saved') saves"
}
one 12 30000 9251 &
one 13 70000 9251 &
one 14 110000 9251 &
one 15 150000 9251 &
one 16 200000 5251 &
wait
log "all five runs finished"
