"""Would the thesis EDMD of Code 157a gain from a second past save? (PROTOCOL_157, amendment of December 24, 2026.) At POD
rank 1000 and 2000 with 30,000 random features (what one GPU holds): one save against two, feature scale and ridge tuned
for each on hold-out runs 8 and 9 by the common rule (both neighbours of the chosen scale evaluated), seed 1. Training
runs, tanh features, ridge definition and clipping are Code 157a's; coordinates are computed on the 64 x 64 band.
Usage: P159_N=64 python history157a.py --out history157a.json [--data kf128_trainval.h5] [--dry]"""
import argparse
import json

import torch

import pilot159 as pilot

RIDGES = [10.0 ** e for e in range(-12, -2)]
SCALES = [2.0 ** e for e in range(-7, 3)]


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="kf128_trainval.h5"); p.add_argument("--out", required=True); p.add_argument("--dry", action="store_true"); a = p.parse_args()
    pilot.TRAIN[:] = [1, 2, 10, 11, 12, 13, 14, 15]; D = pilot.load(a.data, pilot.TRAIN + [8, 9], 600 if a.dry else 10 ** 9)
    free = (torch.zeros(pilot.g.nk, device=pilot.DEV), torch.full((pilot.g.nk,), 1e30, device=pilot.DEV)); out = {}      # no extra clipping: Code 157a clips its coordinates

    def score(rank, two, scale):
        m = pilot.GlobalEDMD(D, rank, 300 if a.dry else 30000, scale, 1, RIDGES, hist=two); q = {}
        for i, r in enumerate(RIDGES):
            if m.K[i] is None: continue
            m.pick(i); q[f"{r:.0e}"] = pilot.rollout(m.step, D, [8, 9], free, H=20)["20"]
        del m; torch.cuda.empty_cache(); best = min(q, key=q.get)
        pilot.say(f"rank {rank}, {1 + two} past save(s), scale {scale:g}: hold-out Q20 {q[best]:.4f} at ridge {best}; all ridges " + " ".join(f"{v:.4f}" for v in q.values())); return dict(Q20=q[best], ridge=best, by_ridge=q)

    for rank in ((50,) if a.dry else (1000, 2000)):
        for two in (False, True):
            res = {}; todo = [0.0625, 0.125, 0.25]
            while todo:
                for s in todo: res[s] = score(rank, two, s)
                b = min(res, key=lambda s: res[s]["Q20"]); i = SCALES.index(b); todo = [SCALES[j] for j in (i - 1, i + 1) if 0 <= j < len(SCALES) and SCALES[j] not in res]
            out[f"rank {rank}, {1 + two} saves"] = dict(scale=b, **res[b], all={str(s): r["Q20"] for s, r in sorted(res.items())}); json.dump(out, open(a.out, "w"), indent=1)
        one, both = (out[f"rank {rank}, {k} saves"] for k in (1, 2)); change = both["Q20"] / one["Q20"] - 1
        pilot.say(f"RANK {rank}: one save {one['Q20']:.4f} (scale {one['scale']:g}), two saves {both['Q20']:.4f} (scale {both['scale']:g}): {100 * change:+.1f}% -> " + ("two saves help: add a two-save Code 157a" if change < -0.01 else "no gain: Code 157a stays with one save"))


if __name__ == "__main__":
    main()
