"""Errors of the diffusion forecasts that forecast157_early.py made, computed once every model of Code 157 is frozen: scores_hidden.json and
member_mean.npy -> scores.json, in the form forecast157.py writes it. Refuses to run without the list of frozen models, and if the test data
the forecasts were made from differ from the test data of the common test in a single number.
Usage: python unseal157.py --early kf128_test3536_early.h5 --data kf128_test3536.h5 --frozen .../frozen_157.txt --run 35 --out test157/seed1_run35"""
import argparse, json, os
import h5py
import numpy as np
from data import load_runs
from forecast157 import SC


def same(a, b, name):
    with h5py.File(a, "r") as f, h5py.File(b, "r") as g:
        x, y = f[name], g[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        step = 200 if x.ndim > 2 else x.shape[0]
        return all(np.array_equal(x[i:i + step], y[i:i + step]) for i in range(0, x.shape[0], step))


p = argparse.ArgumentParser()
p.add_argument("--early", required=True); p.add_argument("--data", required=True); p.add_argument("--frozen", required=True)
p.add_argument("--run", type=int, required=True); p.add_argument("--out", required=True)
a = p.parse_args()
if not os.path.isfile(a.frozen):
    raise SystemExit("not every model is frozen yet: " + a.frozen)
for name in [f"run_{a.run}/V", f"run_{a.run}/FE", "stats/mean", "stats/std", "stats/dmean", "stats/dstd"]:
    if not same(a.early, a.data, name):
        raise SystemExit(f"{name} differs between {a.early} and {a.data}")
with open(os.path.join(a.out, "scores_hidden.json")) as f:
    res = json.load(f)
mean = np.load(os.path.join(a.out, "member_mean.npy"), mmap_mode="r")
v, fe = load_runs(a.data, [a.run])[a.run]
org = [o - 1 for o in res["origins"]]; hh = mean.shape[1]
q, err = {str(h): [] for h in (2, 5, 20, 40) if h <= hh}, []
for j, o in enumerate(org):
    T = v[o + 1:o + 1 + hh].astype(np.float64); er = SC * ((mean[j].astype(np.float64) - T) ** 2).sum((1, 2, 3))
    e = er + fe[o + 1:o + 1 + hh] - SC * (T ** 2).sum((1, 2, 3)); err.append(er.tolist())
    for h in q:
        q[h].append(float(np.sqrt(e[:int(h)].sum() / fe[o + 1:o + 1 + int(h)].sum())))
res["Q"], res["err_mean"] = q, err
name = os.path.join(a.out, "scores.json")
with open(name + ".tmp", "w") as f:
    json.dump(res, f)
os.replace(name + ".tmp", name)
print(f"{name} written")
