"""Forecasts of the U-Net without noise (Code 157h) on one run, from one network or averaged over several (the 5 seeds), with
the origins and the full-field error of every other model. Writes what forecast159.py writes, so
kolmogorov_flow_157e_test.m reads both in the same way:
    scores.json            origins; Q_h of the averaged forecast at every origin; its squared error (err_mean) and the mean
                           squared distance of a single network's forecast from it (spread), both without the scales finer
                           than the 128 x 128 grid; time of one 20-save forecast with all networks
    member_mean.npy        averaged forecast, (origins, 40 saves, 2, 128, 128); not written with --scores_only
    free_run_fields.npy    with --free_run: 2000 saves of the first network from the first origin
Usage: python forecast157h.py --models runs157h/lr2e-4_200k_s1/model.pt --data kf128_trainval.h5 --run 8 --scores_only --out <folder>
       python forecast157h.py --choice runs157h/choice157h.json --data kf128_test3536.h5 --run 35 --free_run --out test157h/run35"""
import argparse
import json
import os
import time

import numpy as np
import torch

from data import load_runs, load_stats
from forecast157 import H, NFR, SC, origins
from model import UNet
from train157h import Direct

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(file):
    saved = torch.load(file, map_location="cpu")
    net = Direct(UNet(widths=(16, 32, 32, 32)) if saved["smoke"] else UNet())
    net.load_state_dict(saved["ema"])
    return net.to(DEV).eval()


def forecast(net, before, now, saves, st):
    """yield the velocities (batch, 2, 128, 128) of the next saves, each made from the last two"""
    for _ in range(saves):
        with torch.autocast(DEV, torch.bfloat16, enabled=DEV == "cuda"):                 # the number format of the training, as in forecast157.py
            change = net(torch.cat([(before - st["mean"]) / st["std"], (now - st["mean"]) / st["std"]], 1))
        before, now = now, now + change.float() * st["dstd"] + st["dmean"]
        yield now


def energy(v):
    """squared norm of 128 x 128 velocity fields, in the units of the 256 x 256 field"""
    return (SC * (v.double() ** 2).sum((-3, -2, -1))).cpu().numpy()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+"); p.add_argument("--choice", help="choice157h.json, in place of --models")
    p.add_argument("--data", required=True); p.add_argument("--run", type=int, choices=[8, 9, 35, 36], required=True)
    p.add_argument("--out", required=True); p.add_argument("--free_run", action="store_true")
    p.add_argument("--scores_only", action="store_true", help="no large files")
    p.add_argument("--dry", action="store_true", help="600 saves, free run of 200")
    a = p.parse_args()
    choice = json.load(open(a.choice)) if a.choice else {"name": ", ".join(a.models), "models": a.models}
    nets = [load(f) for f in choice["models"]]
    st = {k: torch.tensor(v, device=DEV).view(1, 2, 1, 1) for k, v in load_stats(a.data).items()}
    v, fe = load_runs(a.data, [a.run])[a.run]
    if a.dry:
        v, fe = v[:600], fe[:600]
    v, org = torch.from_numpy(v), np.array(origins(len(v)))
    err, spread, lost = (np.zeros((len(org), H)) for _ in range(3))
    mean = None if a.scores_only else np.zeros((len(org), H, 2, 128, 128), np.float32)
    t0 = time.time()
    for b in range(0, len(org), 32):
        o = org[b:b + 32]; before, now = v[o - 1].to(DEV), v[o].to(DEV)
        for h, states in enumerate(zip(*(forecast(n, before, now, H, st) for n in nets))):
            X = torch.stack(states); mu = X.mean(0); T = v[o + 1 + h].to(DEV)
            err[b:b + 32, h] = energy(mu - T); spread[b:b + 32, h] = energy(X - mu).mean(0); lost[b:b + 32, h] = fe[o + 1 + h] - energy(T)
            if mean is not None:
                mean[b:b + 32, h] = mu.cpu().numpy()
    seconds, total = time.time() - t0, fe[org[:, None] + 1 + np.arange(H)]
    q = lambda e, h: np.sqrt((e + lost)[:, :h].sum(1) / total[:, :h].sum(1))
    Q, single = ({str(h): q(e, h).tolist() for h in (1, 2, 5, 10, 20, 40)} for e in (err, err + spread))

    clock = []                                                                 # one 20-save forecast with all networks
    for o in [org[0]] + [org[i] for i in np.linspace(0, len(org) - 1, 20).round().astype(int)]:             # the first one warms up
        t1 = time.time(); before, now = v[o - 1][None].to(DEV), v[o][None].to(DEV)
        for n in nets:
            for x in forecast(n, before, now, 20, st):
                pass
        x.sum().item(); clock.append(time.time() - t1)

    os.makedirs(a.out, exist_ok=True); free = {}
    if a.free_run:
        o = org[0]; fields = np.zeros((200 if a.dry else NFR, 2, 128, 128), np.float32)
        for t, x in enumerate(forecast(nets[0], v[o - 1][None].to(DEV), v[o][None].to(DEV), len(fields), st)):
            fields[t] = x[0].cpu().numpy()
        np.save(os.path.join(a.out, "free_run_fields.npy"), fields)
        free = {"start_origin": int(o) + 1, "energy": energy(torch.from_numpy(fields)).tolist()}
    if mean is not None:
        np.save(os.path.join(a.out, "member_mean.npy"), mean)
    rms = lambda d: {h: float(np.sqrt(np.mean(np.square(x)))) for h, x in d.items()}
    json.dump({"run": a.run, "name": choice["name"], "models": choice["models"], "origins": (org + 1).tolist(), "Q": Q, "Q_single": single,
               "Qrms": rms(Q), "Qrms_single": rms(single), "err_mean": err.tolist(), "spread": spread.tolist(), "seconds": seconds,
               "forecast_20_seconds": float(np.median(clock[1:])), "free_run": free}, open(os.path.join(a.out, "scores.json"), "w"))
    show = lambda d: " ".join(f"{x:.4f}" for x in rms(d).values())
    print(f"{choice['name']}: {len(nets)} network(s), run {a.run}, {len(org)} origins, Q1/2/5/10/20/40 {show(Q)}"
          + (f" | without averaging {show(single)}" if len(nets) > 1 else "") + f" | one 20-save forecast {np.median(clock[1:]):.2f} s")


if __name__ == "__main__":
    main()
