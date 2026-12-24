"""Code 157h rule: Code 157d's (select157.py) for the U-Net without noise. Learning rate x training steps on hold-out Q20 of
seed-1 networks, with the same starting grid, ladders and 24-hour cap. Two differences: there are no sampling steps to choose,
and the score uses all 493 origins of runs 8+9, like every model except the diffusion one (it uses 100 to save time).
Writes missing157h.txt with the networks still needed, one per line (<learning rate> <training steps> <seed>), or, once the
choice is settled and its 5 seeds are trained, choice157h.json.   Usage: python select157h.py"""
import json
import math
import os

from select157 import K0, K_CAP_H, K_LAD, LR0, LR_LAD, NS, neighbours, over_cap

ROOT = "runs157h_dry" if os.environ.get("DRY") == "1" else "runs157h"            # the dry run: tiny networks, the same rule


def folder(tag, k, seed=1):
    return f"{ROOT}/lr{tag}_{k // 1000}k_s{seed}"


def score(tag, k, seed=1, h="20"):
    """hold-out Q_h of one network: root mean square over the origins of both runs, or None if it is not trained yet"""
    files = [f"{folder(tag, k, seed)}/holdout_run{r}/scores.json" for r in (8, 9)]
    if not all(os.path.exists(f) for f in files):
        return None
    q = [x for f in files for x in json.load(open(f))["Q"][h]]
    return math.sqrt(sum(x * x for x in q) / len(q))


def need(jobs):
    with open(f"{ROOT}/missing157h.txt", "w") as f:
        f.writelines(f"{tag} {k} {seed}\n" for tag, k, seed in jobs)
    print(f"{len(jobs)} networks needed")


def main():
    if os.path.exists(f"{ROOT}/missing157h.txt"):
        os.remove(f"{ROOT}/missing157h.txt")                                    # a list from an earlier run is never used twice
    rates, lengths = list(LR0), list(K0)
    while True:
        grid = [(tag, k) for tag in rates for k in lengths if not over_cap(k)]
        q = {s: score(*s) for s in grid}
        if None in q.values():
            return need([(*s, 1) for s in grid if q[s] is None])
        for tag in rates:
            print(f"lr {tag}: " + "  ".join(f"{k // 1000}k steps {q[(tag, k)]:.4f}" for k in lengths if (tag, k) in q))
        tag, k = min(grid, key=lambda s: q[s] if math.isfinite(q[s]) else math.inf)
        new_rates, new_lengths = neighbours(tag, LR_LAD, rates), neighbours(k, K_LAD, lengths)
        for n in [n for n in new_lengths if over_cap(n)]:
            print(f"{n} training steps would exceed the {K_CAP_H:g}-hour cap: {k} is at the cap"); new_lengths.remove(n)
        if not new_rates + new_lengths:
            break
        print("extending:", ", ".join([f"lr {n}" for n in new_rates] + [f"{n} training steps" for n in new_lengths]))
        rates, lengths = sorted(rates + new_rates, key=LR_LAD.index), sorted(lengths + new_lengths)
    print(f"choice: lr {tag}, {k} training steps, hold-out Q20 {q[(tag, k)]:.4f} (seed 1)")
    seeds = range(1, NS + 1)
    missing = [(tag, k, s) for s in seeds if score(tag, k, s) is None]
    if missing:
        return need(missing)
    json.dump({"name": f"U-Net, lr {tag}, {k} steps", "lr_tag": tag, "train_steps": k, "Q20_seed1": q[(tag, k)], "seeds": list(seeds),
               "Q20_seeds": [score(tag, k, s) for s in seeds], "models": [f"{folder(tag, k, s)}/model.pt" for s in seeds],
               "results": {f"{t}|{n}": v for (t, n), v in q.items()}}, open(f"{ROOT}/choice157h.json", "w"), indent=1)
    print(f"{ROOT}/choice157h.json written")


if __name__ == "__main__":
    main()
