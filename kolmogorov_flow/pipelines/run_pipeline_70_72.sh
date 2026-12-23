#!/bin/bash
# Automatic pipeline (PROTOCOL_71 amendment): finish the Code 70 runs, then Codes 71 and 72.
# Run as: nohup caffeinate -i bash run_pipeline_70_72.sh > /dev/null 2>&1 &
D="$HOME/Documents/MATLAB/drive_mirror"; REPO="$HOME/Documents/MATLAB/masters-thesis-DMD/kolmogorov_flow"
ML="/Applications/MATLAB_R2026b.app/bin/matlab"; T12=10001; T34=5001; LOG="$D/pipeline.log"
cnt() { ls "$D/long_run_$1" | grep -c '^diablo.saved'; }
pid() { for p in $(pgrep -x diablo_randphase); do
          c=$(lsof -a -d cwd -p "$p" -Fn 2>/dev/null | grep '^n'); [[ "$c" == *"long_run_$1" ]] && echo "$p"; done; }
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
stoprun() { p=$(pid "$1"); if [ -n "$p" ]; then kill -CONT "$p"; kill "$p"; log "stopped run $1 at $(cnt "$1") saves"; fi; }
log "pipeline started; runs: $(cnt 1) $(cnt 2) $(cnt 3) $(cnt 4)"
while true; do
  done12=1
  for i in 1 2; do if [ "$(cnt $i)" -ge $T12 ]; then [ -n "$(pid $i)" ] && stoprun $i; else done12=0; fi; done
  [ $done12 -eq 1 ] && break; sleep 60
done
for i in 1 2; do stoprun $i; done
for i in 3 4; do p=$(pid $i); [ -n "$p" ] && kill -CONT "$p" && log "resumed run $i at $(cnt $i) saves"; done
while true; do
  done34=1
  for i in 3 4; do if [ "$(cnt $i)" -ge $T34 ]; then [ -n "$(pid $i)" ] && stoprun $i; else done34=0; fi; done
  [ $done34 -eq 1 ] && break; sleep 60
done
for i in 1 2 3 4; do stoprun $i; done
sleep 20; log "all runs stopped: $(cnt 1) $(cnt 2) $(cnt 3) $(cnt 4)"
cd "$REPO" && "$ML" -batch "run('kolmogorov_flow_71_long_learnability.m')" > "$D/long_71_console.txt" 2>&1
log "Code 71 exited with status $?"
cd "$REPO" && "$ML" -batch "run('kolmogorov_flow_72_long_validation.m')" > "$D/long_72_console.txt" 2>&1
log "Code 72 exited with status $?"
log "pipeline finished"
