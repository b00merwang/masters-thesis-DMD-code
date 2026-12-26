#!/bin/bash
# Usage on Sol, once every Code 157 and 159 model is chosen and saved: bash freeze157.sh
# Writes long_157/frozen_157.txt: the SHA-256 of every code file of the comparison, the training data, and every model file
# that Code 157e uses (EDMD and two-scale, the 3 x 5 FNO networks (64 x 64; 128 x 128; 128 x 128 with two past saves), the
# reservoir, the 5 diffusion networks, the 5 U-Nets without noise, the two local EDMDs of Code 159 with all their seeds). Never overwrites.
set -e
U=/scratch/bhwang10/k154; D=$U/drive_mirror; C=$U/masters-thesis-DMD/kolmogorov_flow; P=/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow; SD=$P/sol_diffusion
L=$D/long_157/frozen_157.txt; mkdir -p $D/long_157; [ -f $L ] && { echo "$L exists: Code 157 is already frozen" >&2; exit 1; }
[ -s $D/long_160/frozen_160.txt ] || { echo "list the earlier models first: $D/long_160/frozen_160.txt (PROTOCOL_160)" >&2; exit 1; }
[ ! -f $D/long_157/frozen_157d.txt ] || sha256sum -c --quiet $D/long_157/frozen_157d.txt   # the diffusion model was frozen earlier
F=( $C/kolmogorov_flow_157a_edmd.m $C/kolmogorov_flow_157b_fno.m $C/kolmogorov_flow_157c_reservoir.m $C/kolmogorov_flow_157e_test.m $C/kolmogorov_flow_157f_fno128.m $C/kolmogorov_flow_157g_fno128_two.m
    $SD/forecast157.py $SD/forecast157_resume.py $SD/model.py $SD/data.py $SD/train157.py $SD/kf128_trainval.h5 $SD/choice157d.json
    $SD/train157h.py $SD/select157h.py $SD/forecast157h.py $SD/runs157h/choice157h.json
    $D/long_157a/coords_157a.mat $D/long_157a/models_157a.mat $D/long_157a/choices_157a.mat
    $D/long_157b/prep_157b.mat $D/long_157b/choices_157b.mat $D/long_157c/models_157c.mat $D/long_157c/choices_157c.mat
    $D/long_157f/prep_157f.mat $D/long_157f/choices_157f.mat $D/long_157g/prep_157g.mat $D/long_157g/choices_157g.mat
    $P/sol_159/local_edmd.py $P/sol_159/fit159.py $P/sol_159/select159.py $P/sol_159/forecast159.py $D/long_159/choice159a.json $D/long_159/choice159b.json )
F+=( $(cat $D/long_157b/final_networks.txt) $(cat $D/long_157f/final_networks.txt) $(cat $D/long_157g/final_networks.txt) )
list() { python3 -c "import json, sys; print(' '.join(sys.argv[2] + m for m in json.load(open(sys.argv[1]))['models']))" "$1" "$2"; }
F+=( $(list $SD/choice157d.json $SD/) $(list $SD/runs157h/choice157h.json $SD/) ); N9=( $(list $D/long_159/choice159a.json "") $(list $D/long_159/choice159b.json "") ); F+=( "${N9[@]}" )
for f in "${F[@]}"; do test -f "$f" || { echo "missing: $f" >&2; exit 1; }; done
[ ${#F[@]} -eq $((59 + ${#N9[@]})) ] && { [ ${#N9[@]} -eq 6 ] || [ ${#N9[@]} -eq 10 ]; } || { echo "unexpected number of files: ${#F[@]}, of them ${#N9[@]} local EDMDs" >&2; exit 1; }
sha256sum "${F[@]}" > $L.tmp && mv $L.tmp $L
echo "frozen: ${#F[@]} files listed in $L"; cat $L
