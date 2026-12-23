#!/bin/bash
# Source from a job script: run_matlab "<command for matlab -batch>" (the command must start with disp(version)).
# Restarts MATLAB, up to 6 attempts in all, when it cannot check out a license (many MATLAB jobs share ASU's network
# license; 10 minutes apart) or when it has not printed its version 15 minutes after starting (a stalled start-up would
# otherwise hold the job until its time limit). Any other error is returned. MATLAB's output goes to the job log.
run_matlab() {
  local log rc t pid tp w up
  log=$(mktemp)
  for t in 1 2 3 4 5 6; do
    : > "$log"; matlab -batch "$1" > "$log" 2>&1 &
    pid=$!; tail -n +1 -f --pid=$pid "$log" & tp=$!
    w=0; up=0
    while kill -0 $pid 2>/dev/null; do
      if [ $up = 0 ] && grep -q "(R20[0-9][0-9][ab])" "$log"; then up=1; fi
      if [ $up = 0 ] && [ $w -ge ${RUN_MATLAB_STARTUP:-900} ]; then
        echo "MATLAB printed nothing for $((w/60)) minutes after starting (attempt $t): stopping it and starting again"
        pkill -TERM -P $pid 2>/dev/null; kill -TERM $pid 2>/dev/null; sleep 15; pkill -KILL -P $pid 2>/dev/null; kill -KILL $pid 2>/dev/null; up=stalled; break
      fi
      sleep 5; w=$((w+5))
    done
    wait $pid; rc=$?; wait $tp 2>/dev/null
    [ "$up" = stalled ] && { rc=1; continue; }
    if [ "$rc" -ne 0 ] && grep -qi "license checkout failed\|licensing error\|license manager error\|unable to check out" "$log"; then
      echo "MATLAB license unavailable (attempt $t); retrying in 10 minutes"; sleep 600; continue
    fi
    break
  done
  rm -f "$log"; return "$rc"
}
