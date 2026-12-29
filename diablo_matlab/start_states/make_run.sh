#!/bin/bash
# Makes one flow run of the thesis from its start state: bash make_run.sh <run, 1 to 36> <solver program> <work folder>
# Solver program: randphase/diablo, built by ../fortran_check/build_sol.sh. Lengths of the runs: runs.txt.
# Output: <work folder>/drive_mirror/long_run_<run>/diablo.saved.*, one save every 100 steps (0.2 time units). STEPS=200 makes a short test run.
set -euo pipefail
R=$1; B=$(realpath "$2"); mkdir -p "$3"; W=$(cd "$3" && pwd); H=$(cd "$(dirname "$0")" && pwd); S=$(printf 'run_%02d.start' "$R")
N=${STEPS:-$(awk -v r="$R" '$1 == r {print $3}' "$H/runs.txt")}; [ -n "$N" ] || { echo "no run $R"; exit 1; }
D=$W/drive_mirror/long_run_$R; [ ! -e "$D" ] || { echo "$D exists"; exit 1; }
(cd "$H" && grep " $S\$" SHA256SUMS.txt | sha256sum -c --quiet -); mkdir -p "$D"; cp "$H/$S" "$D/diablo.start"
sed -E "s/^( *)1500000( +0\.002 )/\1$N\2/" "$H/../fortran_check/input_code70_long_runs.dat" > "$D/input.dat"; cp "$H/../fortran_check/input_per_codes62_68_70.dat" "$D/input_per.dat"
grep -qE "^ *$N +0\.002 " "$D/input.dat"; cd "$D"; "$B" > run.log 2>&1; echo "run $R: $(ls | grep -c '^diablo.saved') saves"
