#!/bin/bash
# Source from a job script: run_matlab "<command for matlab -batch>". Retries up to 6 times, 10 minutes apart, when
# MATLAB cannot check out a license (many MATLAB jobs share ASU's network license); any other error is returned.
run_matlab() {
  local log rc t
  log=$(mktemp)
  for t in 1 2 3 4 5 6; do
    matlab -batch "$1" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ] && grep -qi "license checkout failed\|licensing error\|license manager error\|unable to check out" "$log"; then
      echo "MATLAB license unavailable (attempt $t); retrying in 10 minutes"; sleep 600; continue
    fi
    break
  done
  rm -f "$log"; return "$rc"
}
