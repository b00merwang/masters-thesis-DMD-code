"""Code 161: scores of the fits of parts161.py on test runs 35 and 36, next to the frozen full model (PROTOCOL_161).
python score161.py --out DIR --code159 DIR --data kf128_test3536.h5 [--dry: hold-out runs 8 and 9 from the given file]
python score161.py --compare A.json B.json     stops with an error if two fits differ"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HS = ("2", "5", "20", "40")


def draws(sizes, count=10000):
    """the block bootstrap of Codes 150-157: blocks of 5 consecutive start points, drawn within each run"""
    r = np.random.default_rng(1); out, start = [], 0
    for n in sizes:
        s = r.integers(0, n - 4, (count, -(-n // 5)))
        out.append(start + (s[:, :, None] + np.arange(5)).reshape(count, -1)[:, :n]); start += n
    return np.concatenate(out, 1)


def compare(a, b):
    a, b = (json.load(open(f)) for f in (a, b)); worst = 0
    assert len(a["scores"]) == len(b["scores"]), "different numbers of passes"
    for x, y in zip(a["scores"], b["scores"]):
        assert x["columns"] == y["columns"]
        worst = max([worst, abs(x["one_save_error"] / y["one_save_error"] - 1)] + [abs(x["Q"][h] / y["Q"][h] - 1) for h in ("1", "2", "5")])
    print(f"part 'all' against the frozen code: largest relative difference {worst:.1e}"); assert worst < 1e-3


def main():
    p = argparse.ArgumentParser(); p.add_argument("--compare", nargs=2); p.add_argument("--out"); p.add_argument("--code159"); p.add_argument("--data"); p.add_argument("--dry", action="store_true"); a = p.parse_args()
    if a.compare: return compare(*a.compare)
    runs = (8, 9) if a.dry else (35, 36); choices = {} if a.dry else {"full": os.path.join(a.code159, "choice159b.json")}; hold = {}
    for f in sorted(glob.glob(os.path.join(a.out, "*-b-*_s1.json"))):
        d = json.load(open(f)); c = f.replace("_s1.json", "_choice.json"); choices[d["name"]] = c
        hold[d["name"]] = dict(Q=d["Q"], passes=d["passes"], parameters=d["parameters"], fit_seconds=d["fit_seconds"], by_pass=[s["Q"] for s in d["scores"]], one_save=[s["one_save_error"] for s in d["scores"]])
        json.dump(dict(name=d["name"], passes=d["passes"], seeds=[1], models=[f.replace(".json", ".pt")]), open(c, "w"))
    Q, sizes = {}, None
    for name, c in choices.items():
        s = []
        for r in runs:
            o = os.path.join(a.out, f"test_{name}_run{r}")
            if not os.path.exists(os.path.join(o, "scores.json")):
                subprocess.run([sys.executable, "forecast159.py", "--choice", c, "--data", a.data, "--run", str(r), "--scores_only", "--out", o] + (["--dry"] if a.dry else []), check=True)
            s.append(json.load(open(os.path.join(o, "scores.json"))))
        here = [len(x["origins"]) for x in s]; assert sizes in (None, here); sizes = here
        Q[name] = {h: np.array(sum((x["Q"][h] for x in s), [])) for h in HS}
    ix = draws(sizes); rms = lambda v: np.sqrt((v ** 2).mean(-1)); ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist(); table = {}
    for name in Q:
        table[name] = {h: [float(rms(q)), *ci(rms(q[ix]))] for h, q in Q[name].items()}
        print(f"{name:32s}", "  ".join(f"Q{h} {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]" for h, v in table[name].items()), "| hold-out Q20", f"{hold[name]['Q']['20']:.4f}, {hold[name]['passes']} passes" if name in hold else "")
    gain = {}
    if "full" in Q:
        b = Q["full"]["20"]; assert abs(table["full"]["20"][0] - 0.034789) < 1e-4, "the full model does not give its score of Code 157e"
        for name in Q:
            if name == "full": continue
            d = Q[name]["20"] - b; gain[name] = [float(d.mean() / b.mean()), *ci(d[ix].mean(1) / b[ix].mean(1))]
            print(f"{name:32s} against the full model, mean Q20: {100 * gain[name][0]:+.1f}% [{100 * gain[name][1]:+.1f}, {100 * gain[name][2]:+.1f}]")
    json.dump(dict(runs=runs, holdout=hold, test=table, against_full=gain, per_origin={n: {h: v.tolist() for h, v in q.items()} for n, q in Q.items()}), open(os.path.join(a.out, "results_161.json"), "w"))


if __name__ == "__main__":
    main()
