"""The Code 159 rule for one kind of local EDMD (a or b), read from the saved hold-out scores (fit159.py). Stdlib only.

Search, one setting at a time, on hold-out Q20 (seed 1): start at START, evaluate the neighbours on both sides of every
setting while the others stay fixed, and move to the best result. If several changes help, they are also tried together. The
search ends when no neighbour is better, so every chosen value then has an evaluated neighbour on both sides (or sits at the
end of its ladder, which is reported). The grid costs the most and is tried once nothing else helps. The number of passes is
settled inside every fit. If the chosen model has random parts, seeds 2-5 are fitted too.

Writes missing159<kind>.txt with the fits still needed, one per line ("<name> <seed> <passes, 0 = by the rule> <hours>"), or,
once everything is there, choice159<kind>.json.   Usage: python select159.py <a|b> <folder with the scores>"""
import json
import math
import os
import sys

ORDER = {"a": ["features", "patch", "scale", "noise", "history", "grid"], "b": ["products", "patch", "noise", "history", "grid"]}
LADDER = dict(features=[128, 256, 512, 1024, 2048, 4096], products=[2, 3, 5, 8, 12], patch=[1, 2, 3, 5, 8, 12],
              scale=[0.0625, 0.125, 0.25, 0.5, 1, 2, 4], noise=[0, 0.25, 0.5, 1, 2, 4, 8], history=[1, 2], grid=[64, 128])   # features and products were cut on December 25 (PROTOCOL_159)
START = {"a": dict(features=1024, patch=2, scale=0.5, noise=1, history=1, grid=64), "b": dict(products=8, patch=5, noise=0, history=2, grid=128)}
SEEDS = 5
if os.environ.get("DRY") == "1":                                                # short ladders and small models for the dry run
    LADDER = dict(features=[64, 128, 256], products=[2, 3, 5], patch=[1, 2, 3], scale=[0.25, 0.5, 1], noise=[0, 0.5, 1, 2], history=[1, 2], grid=[64, 128])
    START = {"a": dict(features=128, patch=2, scale=0.5, noise=1, history=1, grid=64), "b": dict(products=3, patch=2, noise=0, history=2, grid=64)}
    SEEDS = 2


def name(kind, s):
    return "-".join([kind] + [f"{s[k]:g}" for k in ORDER[kind]])


def neighbours(kind, s, keys):
    """[(changed setting, new value, whole setting)] one step down and up every ladder"""
    out = []
    for k in keys:
        if k == "grid" and kind == "a" and SEEDS == 5: continue                 # 159a stays on 64 x 64 (cost; PROTOCOL_159, December 25)
        i = LADDER[k].index(s[k])
        out += [(k, LADDER[k][j], {**s, k: LADDER[k][j]}) for j in (i - 1, i + 1) if 0 <= j < len(LADDER[k])]
    return out


def hours(kind, s):
    """a generous time for the job limit only: never used by the rule (the cap is checked by the fit itself)"""
    points = (s["grid"] / 64) ** 2; columns = s["features"] if kind == "a" else (s["products"] * (1 + s["history"])) ** 2 + 60
    return min(26, max(1.4, points * max(0.4 * columns / 512, 2.4 * (columns / 2048) ** 2)))


def search(kind, score, log=lambda *x: None):
    """follow the rule. score(name) -> Q20 or None. Returns (chosen setting, []) or (current setting, [missing settings])"""
    def q(s):
        v = score(name(kind, s)); return math.inf if v is not None and not math.isfinite(v) else v

    here = dict(START[kind]); cheap = [k for k in ORDER[kind] if k != "grid"]
    while True:
        moved = False
        for keys in (cheap, ["grid"]):
            near = neighbours(kind, here, keys)
            if not near: continue
            missing = [s for s in [here] + [n[2] for n in near] if q(s) is None]
            if missing: return here, missing
            best = min((n[2] for n in near), key=q); better = {}
            for k, v, s in near:
                if q(s) < q(here) and (k not in better or q(s) < q({**here, k: better[k]})): better[k] = v
            if len(better) > 1:
                both = {**here, **better}
                if q(both) is None: return here, [both]
                if q(both) < q(best): best = both
            log(f"at {name(kind, here)} (Q20 {q(here):.4f}; inf = over the 24-hour cap): " + ", ".join(f"{k} {v:g} {q(s):.4f}" for k, v, s in near) + (f"; together {name(kind, both)} {q(both):.4f}" if len(better) > 1 else ""))
            if q(best) < q(here): here, moved = best, True; break
        if not moved: return here, []


def main():
    kind, folder = sys.argv[1], sys.argv[2]; f = f"missing159{kind}.txt"; lines = []
    if os.path.exists(f): os.remove(f)                                          # a list from an earlier run is never used twice

    def read(n, seed=1):
        p = os.path.join(folder, f"{n}_s{seed}.json"); return json.load(open(p)) if os.path.exists(p) else None

    def write(jobs):
        open(f, "w").write("".join(f"{n} {s} {p} {h:.1f}\n" for n, s, p, h in jobs)); print(f"{len(jobs)} fits needed ({f})")

    def log(*x): lines.append(" ".join(x)); print(lines[-1])

    chosen, missing = search(kind, lambda n: (read(n) or {"Q20": None})["Q20"], log)
    if missing: return write([(name(kind, s), 1, 0, hours(kind, s)) for s in missing])
    n = name(kind, chosen); r = read(n); ends = [f"{k} {chosen[k]:g}" for k in ORDER[kind] if k not in ("history", "grid") and chosen[k] in (LADDER[k][0], LADDER[k][-1])]
    log(f"choice: {n}, {r['passes']} passes, hold-out Q20 {r['Q20']:.4f} (seed 1)" + (f"; at the end of its ladder: {', '.join(ends)}" if ends else ""))
    seeds = list(range(1, SEEDS + 1)) if kind == "a" or chosen["noise"] > 0 else [1]
    missing = [s for s in seeds if read(n, s) is None]
    if missing: return write([(n, s, r["passes"], hours(kind, chosen)) for s in missing])
    json.dump(dict(kind=kind, name=n, setting=chosen, passes=r["passes"], Q20_seed1=r["Q20"], seeds=seeds, models=[os.path.join(folder, f"{n}_s{s}.pt") for s in seeds],
                   parameters=r["parameters"], fit_seconds=[read(n, s)["fit_seconds"] for s in seeds], log=lines), open(f"choice159{kind}.json", "w"), indent=1)
    print(f"choice159{kind}.json written")


if __name__ == "__main__":
    main()
