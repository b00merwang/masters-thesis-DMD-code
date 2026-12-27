#!/bin/bash
# On the login node, in the background: every 4 minutes one request round (short_workers.sh), for at most 24 hours. Only the early test
# forecasts ask regularly from inside a worker, so this is needed when none of them runs. Stop it with: touch $POOL/STOP_ASK
export POOL=${POOL:-/scratch/bhwang10/k154/pool}; HERE=$(dirname "$(readlink -f "$0")"); mkdir -p "$POOL/asked"
for ((k = 0; k < 720; k++)); do
  [ -e "$POOL/STOP_ASK" ] && exit 0
  mkdir "$POOL/asked/$(( $(date +%s) / 240 ))" 2>/dev/null && { date "+%b %d %I:%M:%S %p (loop)"; timeout 100 bash "$HERE/short_workers.sh" 6; }
  sleep 120
done
