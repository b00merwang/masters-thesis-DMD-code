#!/bin/bash
# Usage on Sol, once every Code 157 model is chosen and saved: bash freeze157.sh
# Writes long_157/frozen_157.txt: the SHA-256 of every Code 157 code file, the training data, and every model file that
# Code 157e uses (EDMD and two-scale, the 2 x 5 FNO networks (64 x 64 and 128 x 128), the reservoir, the 5 diffusion networks). Never overwrites.
set -e
U=/scratch/bhwang10/k154; D=$U/drive_mirror; C=$U/masters-thesis-DMD/kolmogorov_flow; SD=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
L=$D/long_157/frozen_157.txt; mkdir -p $D/long_157; [ -f $L ] && { echo "$L exists: Code 157 is already frozen" >&2; exit 1; }
F=( $C/kolmogorov_flow_157a_edmd.m $C/kolmogorov_flow_157b_fno.m $C/kolmogorov_flow_157c_reservoir.m $C/kolmogorov_flow_157e_test.m $C/kolmogorov_flow_157f_fno128.m
    $SD/forecast157.py $SD/model.py $SD/data.py $SD/train157.py $SD/kf128_trainval.h5 $SD/choice157d.json
    $D/long_157a/coords_157a.mat $D/long_157a/models_157a.mat $D/long_157a/choices_157a.mat
    $D/long_157b/prep_157b.mat $D/long_157b/choices_157b.mat $D/long_157c/models_157c.mat $D/long_157c/choices_157c.mat
    $D/long_157f/prep_157f.mat $D/long_157f/choices_157f.mat )
F+=( $(cat $D/long_157b/final_networks.txt) $(cat $D/long_157f/final_networks.txt) )
F+=( $(cd $SD && python3 -c "import json; print(' '.join('$SD/' + m for m in json.load(open('choice157d.json'))['models']))") )
for f in "${F[@]}"; do test -f "$f" || { echo "missing: $f" >&2; exit 1; }; done
[ ${#F[@]} -eq 35 ] || { echo "expected 35 files, found ${#F[@]}" >&2; exit 1; }
sha256sum "${F[@]}" > $L.tmp && mv $L.tmp $L
echo "frozen: ${#F[@]} files listed in $L"; cat $L
