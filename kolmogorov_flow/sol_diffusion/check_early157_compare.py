"""Last step of check_early157.sbatch: python check_early157_compare.py <folder of the check>. The forecasts must agree in every bit, the hidden
result may hold no error, and the errors must agree up to the 32-bit rounding of forecast157.py's sum over the truth."""
import glob, json, os, sys
import h5py
import numpy as np

T = sys.argv[1]
a, b, h = (json.load(open(f"{T}/{x}")) for x in ("plain/scores.json", "early/scores.json", "early/scores_hidden.json"))
npy = sorted(os.path.basename(x) for x in glob.glob(T + "/plain/*.npy"))
assert npy and npy == sorted(os.path.basename(x) for x in glob.glob(T + "/early/*.npy")), npy
for x in npy:
    assert np.array_equal(np.load(f"{T}/plain/{x}"), np.load(f"{T}/early/{x}")), x
assert not {"Q", "err_mean"} & set(h) and set(a) == set(b) and a["spread"] == b["spread"] and a["origins"] == b["origins"]
e = np.max(np.abs(np.array(a["err_mean"]) / np.array(b["err_mean"]) - 1)); assert e < 1e-4, e
with h5py.File(T + "/run8.h5", "r") as f:
    fe = f["run_35/FE"][()].ravel()
worst = 0.0
for k in a["Q"]:
    for j, o in enumerate(a["origins"]):                            # difference of the squared errors per save, in 32-bit spacings of the energy
        d = abs(a["Q"][k][j] ** 2 - b["Q"][k][j] ** 2) * fe[o:o + int(k)].sum() / int(k)
        worst = max(worst, d / (4 * np.spacing(np.float32(fe[o] / 4))))
print(f"{len(npy)} files of forecasts identical; err_mean agrees to {e:.1e}; squared errors agree to {worst:.2f} 32-bit spacings of the energy")
assert worst < 4, worst
with open(T + "/early.txt") as f:
    text = f.read()
assert "errors not shown" in text and "0.0" not in text
print("EARLY CHECK PASSED")
