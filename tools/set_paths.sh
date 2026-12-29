#!/bin/bash
# Replaces the author's folders on ASU's Sol cluster by yours in every script of this clone. Run once after cloning, on the machine of the experiments:
#     bash tools/set_paths.sh <work folder>
# The work folder gets the data (drive_mirror/), the logs and a link named masters-thesis-DMD to this clone. MATLAB's userpath has to be the work folder.
set -euo pipefail
W=$(mkdir -p "${1:?work folder}" && cd "$1" && pwd); R=$(cd "$(dirname "$0")/.." && pwd)
case "$W$R" in *[\ \#\&]*) echo "folders must not contain a space, # or &"; exit 1;; esac
mkdir -p "$W/drive_mirror"; [ -e "$W/masters-thesis-DMD" ] || ln -s "$R" "$W/masters-thesis-DMD"
grep -rlIE 'bhwang10|C:.Users.mini|/c/Users/mini' "$R" --exclude-dir=.git --exclude=set_paths.sh --exclude='*.md' | while read -r f; do
  sed -i -e "s#/scratch/bhwang10/k154/masters-thesis-DMD#$R#g" -e "s#/scratch/bhwang10/masters-thesis-DMD-code#$R#g" -e "s#/scratch/bhwang10/k154#$W#g" \
         -e "s#/home/bhwang10/pod_backup#$W/pod_backup#g" -e "s#/c/Users/mini/Documents/MATLAB/masters-thesis-DMD#$R#g" -e "s#/c/Users/mini/Documents/MATLAB#$W#g" \
         -e 's#C:\\Users\\mini\\Documents\\MATLAB\\#'"$W"'/#g' "$f"; echo "changed ${f#"$R"/}"
done
echo "left over:"; grep -rnIE 'bhwang10|Users.mini' "$R" --exclude-dir=.git --exclude=set_paths.sh --exclude='*.md' || echo "  nothing"
