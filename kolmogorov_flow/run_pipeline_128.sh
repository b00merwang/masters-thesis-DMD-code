#!/bin/bash
# Code 128: generate runs 8-11 in parallel (PROTOCOL_128, committed before generation).
# Run as: nohup caffeinate -i bash run_pipeline_128.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; LOG="$D/pipeline_128.log"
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
one 8 210000 5251 &
one 9 240000 5251 &
one 10 270000 9251 &
one 11 300000 9251 &
wait
log "all four runs finished"
