"""Code 157 test forecasts of one diffusion network on one sealed run (35 or 36), run only after every Code 157 model
is frozen. Same sampler, members, origins and full-field error as Code 156's forecast.py; one job per (network, run),
and the ensemble over the 5 networks is formed afterwards (kolmogorov_flow_157e_test.m). Saves the 16-member mean at
every origin and lead, per-origin scores, and, for the figures, all members at the 6 figure origins (seed 1 only) and
one free run with all its fields (seed 1 on run 35 only).
Usage: python forecast157.py --model runs157/X/model.pt --data kf128_test3536.h5 --run 35 --steps 50 --seed 1 --out test157/X_run35"""
import argparse, json, os, time
import numpy as np
import torch
from data import load_runs, load_stats
from model import EDM, UNet

H, M, SC, NFR, NFR_FIELDS = 40, 16, 4.0, 2000, 2000


def origins(n):
    return list(range(50, n - H, 20))  # 0-based; MATLAB origins 51:20:n-H, identical for every Code 157 model


def figure_origins(no):
    return [int(np.floor((2 * k - 1) / 12 * (no - 1) + 0.5)) for k in range(1, 7)]  # positions 1/12, 3/12, ..., 11/12 (MATLAB: floor(x+0.5)+1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--run", type=int, choices=[35, 36], required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True, help="network seed (1-5); sets the sampler seed too")
    p.add_argument("--members", type=int, default=M)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--free_run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="few origins and leads, for the dry run")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ck = torch.load(a.model, map_location="cpu")
    dev = "cuda" if torch.cuda.is_available() and not ck["smoke"] else "cpu"
    net = UNet(widths=(16, 32, 32, 32)) if ck["smoke"] else UNet()
    model = EDM(net); model.load_state_dict(ck["ema"]); model = model.to(dev).eval()
    st = load_stats(a.data)
    m, s, dm, ds = (torch.tensor(st[k], device=dev).view(1, 2, 1, 1) for k in ("mean", "std", "dmean", "dstd"))
    v, fe = load_runs(a.data, [a.run])[a.run]
    org = origins(v.shape[0]); hh = H
    if a.smoke:
        org, hh = org[:4], 3
    figpos = set(figure_origins(len(org))) if a.seed == 1 else set()
    os.makedirs(a.out, exist_ok=True)
    mean_store = np.zeros((len(org), hh, 2, 128, 128), dtype=np.float32)
    fig_members = {}
    q = {h: [] for h in (2, 5, 20, 40) if h <= hh}; spread_all, err_all = [], []
    gen = torch.Generator(device=dev).manual_seed(12345 + 1000 * a.seed + a.run)
    t0, G, Mm = time.time(), a.group, a.members
    for g0 in range(0, len(org), G):
        grp = list(range(g0, min(g0 + G, len(org)))); ng = len(grp)
        prev = torch.stack([torch.from_numpy(v[org[j] - 1]) for j in grp]).to(dev).repeat_interleave(Mm, 0)
        cur = torch.stack([torch.from_numpy(v[org[j]]) for j in grp]).to(dev).repeat_interleave(Mm, 0)
        sp, er = np.zeros((ng, hh)), np.zeros((ng, hh)); e = np.zeros((ng, hh))
        for h in range(hh):
            cond = torch.cat([(prev - m) / s, (cur - m) / s], 1)
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d = model.sample(cond, a.steps, gen).float()
            prev, cur = cur, cur + d * ds + dm
            ens = cur.view(ng, Mm, 2, 128, 128)
            for gi, j in enumerate(grp):
                o = org[j]; T = torch.from_numpy(v[o + 1 + h]).to(dev); X = ens[gi]; mu = X.mean(0)
                e[gi, h] = SC * float(((mu - T) ** 2).sum()) + fe[o + 1 + h] - SC * float((T ** 2).sum())
                sp[gi, h] = float(SC * ((X - mu) ** 2).sum((1, 2, 3)).mean()); er[gi, h] = float(SC * ((mu - T) ** 2).sum())
                mean_store[j, h] = mu.cpu().numpy()
                if j in figpos:
                    fig_members.setdefault(j, np.zeros((Mm, hh, 2, 128, 128), dtype=np.float32))[:, h] = X.cpu().numpy()
        for gi, j in enumerate(grp):
            o = org[j]
            for hq in q:
                q[hq].append(float(np.sqrt(e[gi, :hq].sum() / fe[o + 1:o + 1 + hq].sum())))
            spread_all.append(sp[gi].tolist()); err_all.append(er[gi].tolist())
        print(f"run {a.run} seed {a.seed}: origins {g0 + ng}/{len(org)} {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(a.out, "member_mean.npy"), mean_store)
    for j, arr in fig_members.items():
        np.save(os.path.join(a.out, f"members_origin{org[j] + 1}.npy"), arr)  # MATLAB origin index in the file name
    fr = {}
    if a.free_run:
        nfr, nff = (20, 5) if a.smoke else (NFR, NFR_FIELDS)
        prev = torch.from_numpy(v[org[0] - 1])[None].to(dev); cur = torch.from_numpy(v[org[0]])[None].to(dev)
        en = np.zeros(nfr); fields = np.zeros((nff, 2, 128, 128), dtype=np.float32); t1 = time.time()
        for t in range(nfr):
            cond = torch.cat([(prev - m) / s, (cur - m) / s], 1)
            with torch.no_grad(), torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                d = model.sample(cond, a.steps, gen).float()
            prev, cur = cur, cur + d * ds + dm
            en[t] = SC * float((cur ** 2).sum())
            if t < nff:
                fields[t] = cur[0].cpu().numpy()
            if (t + 1) % 200 == 0:
                print(f"free run {t + 1}/{nfr} {time.time() - t1:.0f} s", flush=True)
        np.save(os.path.join(a.out, "free_run_fields.npy"), fields)
        fr = {"start_origin": org[0] + 1, "energy": en.tolist(), "seconds": time.time() - t1}
    res = {"run": a.run, "seed": a.seed, "steps": a.steps, "members": Mm, "model": a.model, "origins": [o + 1 for o in org],
           "figure_origins": sorted(org[j] + 1 for j in fig_members), "Q": {str(k): w for k, w in q.items()},
           "spread": spread_all, "err_mean": err_all, "free_run": fr, "seconds": time.time() - t0}
    json.dump(res, open(os.path.join(a.out, "scores.json"), "w"))
    print(json.dumps({k: float(np.sqrt(np.mean(np.square(w)))) for k, w in q.items()}))


if __name__ == "__main__":
    main()
