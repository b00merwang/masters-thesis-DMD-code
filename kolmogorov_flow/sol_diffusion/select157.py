"""Code 157d rule (Code 150's, as in Code 156's select_setting.py) over learning rate x training steps x sampling
steps, on hold-out Q20 of seed-1 networks. Reads Code 156's 100k-step results (sel_lr*_s*.json) and Code 157's
(sel157_lr*_{K}k_s*.json). Writes missing157d.txt with the jobs still needed, one per line:
  train <lr_tag> <steps> <seed>     select <lr_tag> <steps> <sampling steps>
or, once the choice is settled and all 5 seeds are trained, choice157d.json.
Extensions: learning rate x2 or /2 (at most two beyond 1e-4..4e-4), training steps x2 or /2 (down to 25k; 400k is over
the 24-hour cap at 0.334 s per step), sampling steps 10 below 20 and 200 above 100."""
import glob, json, os, re

LR0, K0, ST0 = ["1e-4", "2e-4", "4e-4"], [100000, 200000], [20, 50, 100]
LR_LAD = ["2.5e-5", "5e-5", "1e-4", "2e-4", "4e-4", "8e-4", "1.6e-3"]
K_LAD, K_CAP_H, SEC_PER_STEP = [25000, 50000, 100000, 200000, 400000], 24.0, 0.334
ST_LAD = [10, 20, 50, 100, 200]
NS = 5


def from156(tag, k, seed=1):
    return k == 100000 and seed == 1 and tag in LR0  # Code 156's networks and selection files, reused


def net_path(tag, k, seed):
    return f"runs/lr{tag}/model.pt" if from156(tag, k, seed) else f"runs157/lr{tag}_{k // 1000}k_s{seed}/model.pt"


def sel_path(tag, k, st):
    return f"sel_lr{tag}_s{st}.json" if from156(tag, k) else f"sel157_lr{tag}_{k // 1000}k_s{st}.json"


def over_cap(k):
    return k * SEC_PER_STEP / 3600 > K_CAP_H


def neighbours(v, lad, grid):
    i = lad.index(v); out = []
    if v == grid[0] and i > 0: out.append(lad[i - 1])
    if v == grid[-1] and i < len(lad) - 1: out.append(lad[i + 1])
    return out


def main():
    if os.path.exists("missing157d.txt"):
        os.remove("missing157d.txt")  # a list from an earlier run is never acted on twice
    G = [list(LR0), list(K0), list(ST0)]
    while True:
        res, missing = {}, []
        for tag in G[0]:
            for k in G[1]:
                if over_cap(k):
                    continue
                for st in G[2]:
                    f = sel_path(tag, k, st)
                    if os.path.exists(f):
                        res[(tag, k, st)] = json.load(open(f))["Qrms"]["20"]
                    else:
                        if not os.path.exists(net_path(tag, k, 1)) and ("train", tag, k, 1) not in missing:
                            missing.append(("train", tag, k, 1))
                        missing.append(("select", tag, k, st))
        if missing:
            open("missing157d.txt", "w").write("".join(" ".join(map(str, m)) + "\n" for m in missing))
            print(f"{len(missing)} jobs needed (missing157d.txt)"); return
        (tb, kb, sb), qb = min(res.items(), key=lambda kv: kv[1])
        for tag in G[0]:
            for k in G[1]:
                print(f"lr {tag} {k // 1000}k: " + "  ".join(f"steps {st}: {res[(tag, k, st)]:.4f}" if (tag, k, st) in res else f"steps {st}: over cap" for st in G[2]))
        added = False
        for d, (v, lad) in enumerate([(tb, LR_LAD), (kb, K_LAD), (sb, ST_LAD)]):
            for nv in neighbours(v, lad, G[d]):
                if d == 1 and over_cap(nv):
                    print(f"training steps {nv} would exceed the {K_CAP_H:g}-hour cap: {kb} is at the cap"); continue
                G[d] = sorted(G[d] + [nv], key=lad.index); added = True; print(f"extending: {['lr', 'training steps', 'sampling steps'][d]} {nv}")
        if not added:
            break
    print(f"choice: lr {tb}, {kb} training steps, {sb} sampling steps, hold-out Q20 {qb:.4f} (seed 1)")
    missing = [("train", tb, kb, s) for s in range(1, NS + 1) if not os.path.exists(net_path(tb, kb, s))]
    if missing:
        open("missing157d.txt", "w").write("".join(" ".join(map(str, m)) + "\n" for m in missing))
        print(f"{len(missing)} seed networks needed (missing157d.txt)"); return
    json.dump({"lr_tag": tb, "train_steps": kb, "sampling_steps": sb, "Q20_seed1": qb, "grid": G,
               "models": [net_path(tb, kb, s) for s in range(1, NS + 1)], "results": {f"{t}|{k}|{s}": q for (t, k, s), q in res.items()}},
              open("choice157d.json", "w"), indent=1)
    print("choice157d.json written")


if __name__ == "__main__":
    main()
