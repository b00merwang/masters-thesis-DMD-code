"""Code 162 tuning of the U-Net and the diffusion model with the carried fields: the rule of Codes 157h and 157d again, with their
starting grid, ladders and 24-hour cap. Learning rate x training steps on the hold-out Q20 of seed-1 networks, extended while the best
is at an end. The diffusion model's networks are compared at 100 sampling steps (its former choice); 20, 50 and 200 are then
tried on the chosen network. needs(kind) lists what is missing now, in order; an empty list means that choice162.json is there."""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sol_diffusion"))
from select157 import K0, K_LAD, LR0, LR_LAD, NS, neighbours, over_cap

ROOT = os.environ.get("ROOT162", "/scratch/bhwang10/k154/drive_mirror/long_162")
SAMPLING = (100, 20, 50, 200)


def folder(kind, tag, k, seed): return f"{ROOT}/{kind}/lr{tag}_{k // 1000}k_s{seed}"


def score(*a, **k):
    """hold-out Q20 of a network, or None if it is not there yet (or just being written)"""
    try: return read_score(*a, **k)
    except ValueError: return None


def read_score(kind, tag, k, seed=1, sampling=100):
    d = folder(kind, tag, k, seed)
    if kind == "unet":                                               # all origins of runs 8 and 9, as in Code 157h
        files = [f"{d}/holdout_run{r}/scores.json" for r in (8, 9)]
        if not all(map(os.path.exists, files)): return None
        q = [x for f in files for x in json.load(open(f))["Q"]["20"]]; v = math.sqrt(sum(x * x for x in q) / len(q))
    else:                                                            # 100 origins, as in Code 157d
        f = f"{d}/select_s{sampling}.json"
        if not os.path.exists(f): return None
        v = json.load(open(f))["Qrms"]["20"]
    return v if math.isfinite(v) else math.inf


def needs(kind):
    """[(kind, learning rate, training steps, seed, sampling steps or 0 for a network that needs no score)]"""
    final = f"{ROOT}/{kind}/choice162.json"
    if os.path.exists(final): return []
    rates, lengths = list(LR0), list(K0)
    while True:
        grid = [(t, k) for k in sorted(lengths, reverse=True) for t in rates if not over_cap(k)]; q = {g: score(kind, *g) for g in grid}
        missing = [(kind, *g, 1, 100) for g in grid if q[g] is None]
        if missing: return missing
        tag, k = min(grid, key=q.get); assert math.isfinite(q[(tag, k)]), "no finite setting"
        more_r = neighbours(tag, LR_LAD, rates); more_k = [n for n in neighbours(k, K_LAD, lengths) if not over_cap(n)]
        if not more_r + more_k: break
        rates, lengths = sorted(rates + more_r, key=LR_LAD.index), sorted(lengths + more_k)
    st, tried = 100, {100: q[(tag, k)]}
    seeds = [(kind, tag, k, s, 100 if kind == "unet" else 0) for s in range(2, NS + 1)
             if (score(kind, tag, k, s) is None if kind == "unet" else not os.path.exists(f"{folder(kind, tag, k, s)}/model.pt"))]
    if kind == "diffusion":
        tried = {s: score(kind, tag, k, 1, s) for s in SAMPLING}; seeds += [(kind, tag, k, 1, s) for s in SAMPLING if tried[s] is None]
        if not seeds: st = min(tried, key=tried.get)
    if seeds: return seeds
    json.dump({"kind": kind, "lr_tag": tag, "train_steps": k, "sampling_steps": st, "Q20_seed1": tried[st], "name": f"{kind} with carried fields, lr {tag}, {k} steps",
               "seeds": list(range(1, NS + 1)), "models": [f"{folder(kind, tag, k, s)}/model.pt" for s in range(1, NS + 1)],
               "results": {f"{t}|{n}": v for (t, n), v in q.items()}, "sampling": tried}, open(f"{final}.{os.getpid()}", "w"), indent=1)
    os.replace(f"{final}.{os.getpid()}", final); return []


if __name__ == "__main__":
    for kind in ("unet", "diffusion"): print(kind, needs(kind) or "chosen")
