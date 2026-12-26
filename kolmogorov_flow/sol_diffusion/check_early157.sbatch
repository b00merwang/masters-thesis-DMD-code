#!/bin/bash
#SBATCH -J kf157d_test_check
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-01:30:00
#SBATCH -o logs/test157_%x_%j.out
# Check of the early forecasts on hold-out run 8 (its first 111 saves under the name run_35: 2 origins): forecast157.py as it is, against
# forecast157_early.py stopped once and started again. The forecasts must agree in every bit, no error may be shown, and unseal157.py must give
# forecast157.py's errors.
cd /scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion
source env.sh
set -e
T=test157_early_check_$SLURM_JOB_ID; mkdir $T
python - $T <<'E'
import h5py, sys
with h5py.File("kf128_test3536_dry.h5", "r") as f, h5py.File(sys.argv[1] + "/run8.h5", "w") as g:
    g["run_35/V"] = f["run_8/V"][:111]; fe = f["run_8/FE"][()].ravel()[:111]; g["run_35/FE"] = fe.reshape(-1, 1)
    for k in ("mean", "std", "dmean", "dstd"): g["stats/" + k] = f["stats/" + k][()]
E
cp $T/run8.h5 $T/run8_copy.h5
M=$(python -c "import json; print(json.load(open('choice157d.json'))['models'][0])"); O="--model $M --data $T/run8.h5 --run 35 --steps 100 --seed 1"
python forecast157.py $O --out $T/plain > $T/plain.txt
timeout -s KILL 200 python forecast157_early.py $O --out $T/early || echo "stopped on purpose"
ls $T/early_unfinished | wc -l
python forecast157_early.py $O --out $T/early | tee $T/early.txt
if python unseal157.py --early $T/run8_copy.h5 --data $T/run8.h5 --frozen $T/nothing --run 35 --out $T/early; then echo "FAILED: unsealed without the frozen list"; exit 1; fi
test ! -e $T/early/scores.json; touch $T/frozen.txt
python unseal157.py --early $T/run8_copy.h5 --data $T/run8.h5 --frozen $T/frozen.txt --run 35 --out $T/early
python - $T <<'E'
import json, sys, glob, os
import numpy as np
T = sys.argv[1]; a, b, h = (json.load(open(f"{T}/{x}")) for x in ("plain/scores.json", "early/scores.json", "early/scores_hidden.json"))
npy = sorted(os.path.basename(x) for x in glob.glob(T + "/plain/*.npy")); assert npy == sorted(os.path.basename(x) for x in glob.glob(T + "/early/*.npy")), npy
for x in npy: assert np.array_equal(np.load(f"{T}/plain/{x}"), np.load(f"{T}/early/{x}")), x
assert not {"Q", "err_mean"} & set(h) and set(a) == set(b); assert a["spread"] == b["spread"] and a["origins"] == b["origins"]
r = max(np.max(np.abs(np.array(a["Q"][k]) / np.array(b["Q"][k]) - 1)) for k in a["Q"]); e = np.max(np.abs(np.array(a["err_mean"]) / np.array(b["err_mean"]) - 1))
print(f"{len(npy)} files of forecasts identical; largest relative difference of Q {r:.1e}, of err_mean {e:.1e}"); assert r < 1e-5 and e < 1e-4
E
grep -E "0\.[0-9]{3}" $T/early.txt && { echo "FAILED: a number like an error was printed"; exit 1; }
echo "EARLY CHECK PASSED"
