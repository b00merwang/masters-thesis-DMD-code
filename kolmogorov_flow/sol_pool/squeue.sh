#!/bin/bash
# stands in for squeue inside a worker. For "squeue ... -n <name>" (the queued function of sol_157/attempts.sh) it looks in the
# list of waiting work first and then asks Slurm, leaving out jobs whose own program has already ended; all else goes to Slurm.
HERE=$(dirname "$(readlink -f "$0")"); REAL=${REAL_SQUEUE:-/packages/apps/slurm-x86_64/current/bin/squeue}
N=""; for ((i = 1; i <= $#; i++)); do [ "${!i}" = -n ] && { k=$((i + 1)); N=${!k}; }; done
[ -z "$N" ] && exec "$REAL" "$@"
/usr/bin/python3 "$HERE/pool.py" find "$N"
"$REAL" "$@" | while read -r id rest; do [ -e "${POOL:-/scratch/bhwang10/k154/pool}/main_ended/$id" ] || echo "$id${rest:+ $rest}"; done
