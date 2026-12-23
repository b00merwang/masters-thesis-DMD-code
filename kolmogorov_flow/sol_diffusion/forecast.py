"""Autoregressive ensemble forecasts and full-field scores (Code 156).
Hold-out selection: python forecast.py --model runs/lr2e-4/model.pt --split holdout --steps 50 --out sel_lr2e-4_s50.json
Test (only after freezing): python forecast.py --model ... --split test --data kf128_test34.h5 --steps 50 --out test34"""
import argparse, json, os, time
import numpy as np
import torch
from data import load_runs, load_stats
from model import EDM, UNet

H, M, SC = 40, 16, 4.0  # leads, members, (256/128)^2 Parseval factor


def origins(n):
    return list(range(50, n - H, 20))  # 0-based: MATLAB origins 51:20:n-H


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="kf128_trainval.h5")
    p.add_argument("--split", choices=["holdout", "test"], required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--nsub", type=int, default=100, help="hold-out origins used for selection")
    p.add_argument("--members", type=int, default=M)
    p.add_argument("--group", type=int, default=8, help="origins sampled together")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = torch.load(a.model, map_location="cpu")
    dev = "cuda" if torch.cuda.is_available() and not ck["smoke"] else "cpu"
    net = UNet(widths=(16, 32, 32, 32)) if ck["smoke"] else UNet()
    model = EDM(net); model.load_state_dict(ck["ema"]); model = model.to(dev).eval()
    st = load_stats(a.data)
    m, s, dm, ds = (torch.tensor(st[k], device=dev).view(1, 2, 1, 1) for k in ("mean", "std", "dmean", "dstd"))
    runs = load_runs(a.data, [8, 9] if a.split == "holdout" else [34])
    jobs = [(r, o) for r, (v, _) in runs.items() for o in origins(v.shape[0])]
    if a.split == "holdout":
        jobs = [jobs[i] for i in np.round(np.linspace(0, len(jobs) - 1, a.nsub)).astype(int)]
    hh = H if not ck["smoke"] else 3
    q = {h: [] for h in (2, 5, 20, 40)}; es_all, spread_all, err_all = [], [], []
    mean_store = np.zeros((len(jobs), hh, 2, 128, 128), dtype=np.float32) if a.split == "test" else None
    gen = torch.Generator(device=dev).manual_seed(12345)
    t0, G, Mm = time.time(), (1 if ck["smoke"] else a.group), a.members
    for g0 in range(0, len(jobs), G):
        grp = jobs[g0:g0 + G]; ng = len(grp)
        prev = torch.stack([torch.from_numpy(runs[r][0][o - 1]) for r, o in grp]).to(dev).repeat_interleave(Mm, 0)
        cur = torch.stack([torch.from_numpy(runs[r][0][o]) for r, o in grp]).to(dev).repeat_interleave(Mm, 0)
        e, es, sp, er = (np.zeros((ng, hh)) for _ in range(4))
        for h in range(hh):
            cond = torch.cat([(prev - m) / s, (cur - m) / s], 1)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d = model.sample(cond, a.steps, gen).float()
            prev, cur = cur, cur + d * ds + dm
            ens = cur.view(ng, Mm, 2, 128, 128)
            for gi, (r, o) in enumerate(grp):
                v, fe = runs[r]
                T = torch.from_numpy(v[o + 1 + h]).to(dev); X = ens[gi]; mu = X.mean(0)
                e[gi, h] = SC * float(((mu - T) ** 2).sum()) + fe[o + 1 + h] - SC * float((T ** 2).sum())
                dist = torch.sqrt(SC * ((X - T) ** 2).sum((1, 2, 3)))
                pair = torch.sqrt(SC * ((X[:, None] - X[None]) ** 2).sum((2, 3, 4)))
                es[gi, h] = float(dist.mean() - pair.sum() / (2 * Mm ** 2))
                sp[gi, h] = float(SC * ((X - mu) ** 2).sum((1, 2, 3)).mean()); er[gi, h] = float(SC * ((mu - T) ** 2).sum())
                if mean_store is not None:
                    mean_store[g0 + gi, h] = mu.cpu().numpy()
        for gi, (r, o) in enumerate(grp):
            fe = runs[r][1]
            for hq in q:
                if hq <= hh:
                    q[hq].append(float(np.sqrt(e[gi, :hq].sum() / fe[o + 1:o + 1 + hq].sum())))
            es_all.append(es[gi].tolist()); spread_all.append(sp[gi].tolist()); err_all.append(er[gi].tolist())
        print(f"origins {g0 + ng}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    res = {"split": a.split, "steps": a.steps, "members": a.members, "model": a.model, "jobs": jobs,
           "Q": {str(k): v for k, v in q.items()}, "Qrms": {str(k): float(np.sqrt(np.mean(np.square(v)))) for k, v in q.items() if v},
           "energy_score": es_all, "spread": spread_all, "err_mean": err_all, "seconds": time.time() - t0}
    if a.split == "test":
        os.makedirs(a.out, exist_ok=True)
        json.dump(res, open(os.path.join(a.out, "scores.json"), "w"))
        np.save(os.path.join(a.out, "ensemble_mean.npy"), mean_store)
    else:
        json.dump(res, open(a.out, "w"))
    print(json.dumps(res["Qrms"]))


if __name__ == "__main__":
    main()
