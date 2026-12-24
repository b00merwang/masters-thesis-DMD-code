"""Code 159: fit one setting of the local EDMD on the training runs and score it on hold-out runs 8 and 9.

A setting is written as a name, used for jobs and files:
    a-1024-2-0.5-1-1-64     kind a: 1024 random features, patch half-width 2, feature scale 0.5, noise 1, 1 past save, 64 x 64
    b-8-5-0-2-128           kind b: carried quantities + products of 8 local coefficients, patch half-width 5, noise 0,
                            2 past saves, 128 x 128 grid
The patch is counted in cells of the 64 x 64 grid, the noise in multiples of the model's own one-save error. The number of
passes is not part of the name: passes are added until one does not lower the hold-out Q20 (at most MAX_PASSES), and
all of them are scored. A setting whose first two passes would take more than CAP_HOURS is over the cap (Q20 = infinity).
Results: <out>/<name>_s<seed>.json, model: the same name ending in .pt.
Usage: python fit159.py --name a-1024-2-0.5-1-1-64 --seed 1 --out DIR [--passes 3] [--dry]"""
import argparse
import json
import os
import time

import torch

import local_edmd as le

MAX_PASSES = 6
CAP_HOURS = 24                                                      # the cap of every Code 157 model, for one fit on one A100


def parse(name):
    kind, *v = name.split("-")
    if kind == "a":
        return dict(kind="a", features=int(v[0]), patch=int(v[1]), scale=float(v[2]), noise=float(v[3]), history=int(v[4]), grid=int(v[5]))
    return dict(kind="b", products=int(v[0]), patch=int(v[1]), noise=float(v[2]), history=int(v[3]), grid=int(v[4]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--seed", type=int, default=1); p.add_argument("--out", required=True)
    p.add_argument("--passes", type=int, default=0, help="fit exactly this many passes (0: add passes by the rule)")
    p.add_argument("--data", default="kf128_trainval.h5"); p.add_argument("--dry", action="store_true", help="300 saves per run")
    p.add_argument("--check", default="", help="before the freeze only: score on old test runs 3 and 4 from this file, not on hold-out")
    a = p.parse_args(); setting = parse(a.name); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    say = lambda *x: print(f"[{time.time() - t0:6.0f} s]", *x, flush=True)
    grid = le.Grid(setting["grid"]); cap = 300 if a.dry else None; runs = le.load_runs(a.data, le.TRAIN, grid, cap)
    holdout = le.load_runs(a.check, [3, 4], grid, cap) if a.check else le.load_runs(a.data, le.HOLDOUT, grid, cap); where = "old test runs 3 and 4" if a.check else "hold-out"
    say(f"{a.name}, seed {a.seed}: {sum(len(r['q']) for r in runs.values())} training saves on {le.DEV}")
    scores = []

    def keep_going(model, summaries):
        """score the newest pass on hold-out; go on while Q20 falls"""
        n = len(model.passes)
        if n == 0: return True
        t1 = time.time(); e, _, fe = (torch.cat(x) for x in zip(*(le.squared_errors([model], run) for run in holdout.values())))
        q = le.q_table(e, fe); s = summaries[-1]; scores.append(dict(passes=n, Q=q, sq_per_origin={h: (e[:, :int(h)].sum(1) / fe[:, :int(h)].sum(1)).tolist() for h in ("5", "20", "40")}, **s))
        say(f"pass {n}: {s['columns']} columns, one-save error on run 15 {s['one_save_error']:.4f} (no change {s['no_change']:.4f}), {s['groups']} groups, fit {s['seconds']:.0f} s;",
            f"{where} Q1/2/5/10/20/40 over {len(e)} origins", " ".join(f"{v:.4f}" for v in q.values()), f"({time.time() - t1:.0f} s)")
        if a.passes: return n < a.passes
        return n < (3 if a.dry else MAX_PASSES) and (n == 1 or q["20"] < scores[-2]["Q"]["20"])

    model, _ = le.fit(setting, runs, a.seed, keep_going, say, hours=CAP_HOURS); f = os.path.join(a.out, f"{a.name}_s{a.seed}")
    if len(scores) < 2 and model.over_cap:
        json.dump(dict(name=a.name, setting=setting, seed=a.seed, Q20=float("inf"), over_cap=True), open(f + ".json", "w")); return say(f"{a.name}: over the {CAP_HOURS}-hour cap")
    best = min(scores, key=lambda s: s["Q"]["20"] if s["Q"]["20"] == s["Q"]["20"] else 1e9)
    res = dict(name=a.name, setting=setting, seed=a.seed, over_cap=model.over_cap, passes=best["passes"], Q=best["Q"], Q20=best["Q"]["20"], parameters=model.parameters(best["passes"]),
               fit_seconds=sum(s["seconds"] for s in scores[:best["passes"]]), seconds=time.time() - t0, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if le.DEV == "cuda" else None,
               device=torch.cuda.get_device_name() if le.DEV == "cuda" else "cpu", scores=scores)
    torch.save(model, f + ".tmp"); os.replace(f + ".tmp", f + ".pt")
    json.dump(res, open(f + ".tmp", "w")); os.replace(f + ".tmp", f + ".json")
    say(f"{a.name}: best {best['passes']} passes, {where} Q20 {res['Q20']:.4f}, {res['parameters'] / 1e6:.2f} million fitted numbers, peak GPU memory {res['peak_gpu_gb'] or 0:.0f} GB")


if __name__ == "__main__":
    main()
