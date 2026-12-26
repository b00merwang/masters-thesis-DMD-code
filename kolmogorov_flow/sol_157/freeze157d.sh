#!/bin/bash
# Usage on Sol: bash freeze157d.sh   Freezes the diffusion model alone (long_157/frozen_157d.txt), before its early test forecasts. Never overwrites.
# freeze157.sh checks later that none of these files has changed.
set -e
D=/scratch/bhwang10/k154/drive_mirror/long_157; P=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; SD=$P/sol_diffusion; L=$D/frozen_157d.txt
mkdir -p $D; [ -f $L ] && { echo "$L exists already" >&2; exit 1; }
F=( $SD/forecast157.py $SD/forecast157_resume.py $SD/forecast157_early.py $SD/unseal157.py $SD/model.py $SD/data.py $SD/train157.py $SD/choice157d.json
    $SD/kf128_trainval.h5 $P/kolmogorov_flow_157d_early_export.m )
F+=( $(python3 -c "import json; print(' '.join('$SD/' + m for m in json.load(open('$SD/choice157d.json'))['models']))") )
for f in "${F[@]}"; do test -f "$f" || { echo "missing: $f" >&2; exit 1; }; done; [ ${#F[@]} = 15 ] || { echo "expected 15 files, found ${#F[@]}" >&2; exit 1; }
sha256sum "${F[@]}" > $L.tmp && mv $L.tmp $L; echo "frozen: ${#F[@]} files"; cat $L
