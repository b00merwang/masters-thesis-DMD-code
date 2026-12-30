"""Code 162 tuning of the U-Net and the diffusion model with the carried fields: the rule of Codes 157h and 157d again, with their
starting grid, ladders and 24-hour cap. Learning rate x training steps on the hold-out Q20 of seed-1 networks, extended while the best
is at an end. The diffusion model's networks are compared at 100 sampling steps (its former choice); 20, 50 and 200 are then
tried on the chosen network. The FNO has the rule of Code 157g in three steps (see fno_needs). needs(kind) lists what is missing now, in order; an empty list means that choice162.json is there."""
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


def fno_file(a, p, seed, root=None): return f"{root or ROOT + '/fno/nets'}/net_{a}_p{f'{p:.12g}'.replace('.', 'p')}_s{seed}.mat"


def fno_score(a, p, seed=1, root=None):
    """hold-out Q20 that the training stage saved; inf if the network was over a cap; None if there is no result yet"""
    f = fno_file(a, p, seed, root)
    if not os.path.exists(f): return None
    import h5py
    with h5py.File(f, "r") as h: v = float(h["q"][0, 0])
    return v if math.isfinite(v) else math.inf


def fno_needs(q=fno_score, say=lambda *a: None):
    """Code 157g's rule from the same start (modes 32, width 64): A passes over the data 1, 2, 4, 8, 16; B modes 16, 32, 48 x width 32, 64,
    96; C half, once and twice the passes of A. Every grid grows while its best is at an end. Then seeds 2-5. Returns (missing, choice)."""
    widths = [8, 16, 32, 64, 96, 128]; name = lambda m, w: f"m{m}_w{w}"
    twice = lambda v, d: v * 2.0 ** d if v * 2.0 ** d > 0.2499 else None
    modes = lambda v, d: v + 16 * d if 16 <= v + 16 * d <= 64 else None
    width = lambda v, d: widths[widths.index(v) + d] if 0 <= widths.index(v) + d < len(widths) else None

    def search(grids, grow, get):
        while True:
            combos = [(a, b) for b in grids[1] for a in grids[0]] if len(grids) == 2 else [(a,) for a in grids[0]]
            res = {c: get(*c) for c in combos}; missing = [c for c in combos if res[c] is None]
            if missing: return missing, None, None
            best = min(combos, key=res.get); added = False; assert math.isfinite(res[best]), "no finite setting"
            for i, g in enumerate(grids):
                for end, d in ((g[0], -1), (g[-1], 1)):
                    n = grow[i](best[i], d) if best[i] == end else None
                    if n is not None and n not in g: grids[i] = sorted(grids[i] + [n]); added = True; break
            if not added: return [], best, res[best]

    miss, best, v = search([[1.0, 2.0, 4.0, 8.0, 16.0]], [twice], lambda p: q("m32_w64", p))
    if miss: return [("m32_w64", p, 1) for p, in miss], None
    pA = best[0]; say(f"A: {pA:g} passes, Q20 {v:.4f}")
    miss, best, v = search([[16, 32, 48], [32, 64, 96]], [modes, width], lambda m, w: q(name(m, w), pA))
    if miss: return [(name(*c), pA, 1) for c in miss], None
    a = name(*best); say(f"B: {a}, Q20 {v:.4f}")
    miss, best, v = search([[pA / 2, pA, 2 * pA]], [twice], lambda p: q(a, p))
    if miss: return [(a, p, 1) for p, in miss], None
    say(f"C: {best[0]:g} passes, Q20 {v:.4f}")
    return [(a, best[0], s) for s in range(2, NS + 1) if q(a, best[0], s) is None], dict(kind="fno", setting=a, passes=best[0], Q20_seed1=v)


def needs(kind):
    """[(kind, learning rate, training steps, seed, sampling steps or 0 for a network that needs no score)]"""
    final = f"{ROOT}/{kind}/choice162.json"
    if os.path.exists(final): return []
    if kind == "reservoir":                                          # its rule is in kolmogorov_flow_162_reservoir.m; one job at a time
        d = f"{ROOT}/reservoir"; there = lambda n: os.path.exists(f"{d}/{n}")
        if not there("frozen_code_162_reservoir.txt") or there("need_cpu.txt") or there("cpu_job.txt") or there("done.txt"): return []      # cpu_job.txt: the CPU job does all the rest
        if not there("choice_162.mat"): return [(kind, "run", 0, 1, 0)]
        return ([(kind, "final", 0, s, 0) for s in range(1, NS + 1) if not there(f"final_seed{s}.mat")] or [(kind, "finish", 0, 1, 0)])[:1]
    if kind == "fno":
        if not os.path.exists(f"{ROOT}/fno/frozen_code_162_fno.txt"): return []          # not ready to train yet
        missing, choice = fno_needs()
        if missing: return [("fno", a, p, s, 0) for a, p, s in missing]
        with open(f"{final}.{os.getpid()}", "w") as f: json.dump({**choice, "models": [fno_file(choice["setting"], choice["passes"], s) for s in range(1, NS + 1)]}, f, indent=1)
        os.replace(f"{final}.{os.getpid()}", final); return []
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
    for kind in ("unet", "diffusion", "fno", "reservoir"): print(kind, needs(kind) or ("chosen" if os.path.exists(f"{ROOT}/{kind}/choice162.json") else "not ready"))
