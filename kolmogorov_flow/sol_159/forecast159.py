"""Forecasts of a frozen Code 159 model (all its seeds) on one run: sealed run 35 or 36 for the common test of Code 157, or
hold-out run 8 or 9 for the final hold-out score. Writes the files that forecast157.py writes for the diffusion model, on
the same 128 x 128 velocity grid, so kolmogorov_flow_157e_test.m scores both in the same way:
    member_mean.npy        forecast averaged over the seeds, (origins, 40 saves, 2, 128, 128)
    scores.json            origins; Q_h of the averaged forecast at every origin; its squared error (err_mean) and the mean
                           squared distance of a single seed from it (spread), both without the scales finer than the 128 grid;
                           time of one 20-save forecast with all seeds
    free_run_fields.npy    with --free_run: 2000 saves of seed 1 from the first origin
Usage: python forecast159.py --choice choice159a.json --data kf128_test3536.h5 --run 35 --out test159/a_run35 [--free_run]"""
import argparse
import json
import os
import time

import numpy as np
import torch

import local_edmd as le

M, FREE = 128, 2000                                             # grid of the written velocities; saves of the free run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--choice", required=True); p.add_argument("--data", required=True); p.add_argument("--run", type=int, choices=[8, 9, 35, 36], required=True)
    p.add_argument("--out", required=True); p.add_argument("--free_run", action="store_true"); p.add_argument("--scores_only", action="store_true", help="no large files")
    p.add_argument("--dry", action="store_true", help="600 saves, free run of 200"); a = p.parse_args()
    choice = json.load(open(a.choice)); models = [torch.load(f, map_location=le.DEV, weights_only=False) for f in choice["models"]]; n = choice["passes"]
    fine = le.Grid(M); grid = models[0].grid; cap = 600 if a.dry else None
    truth = le.load_runs(a.data, [a.run], fine, cap)[a.run]; q = le.load_runs(a.data, [a.run], grid, cap)[a.run]["q"] if grid.n != M else truth["q"]
    starts = le.origins(len(q)); mean = np.zeros((len(starts), le.LEADS, 2, M, M), np.float32); err, spread = (np.zeros((len(starts), le.LEADS)) for _ in range(2)); t0 = time.time()
    for b in range(0, len(starts), 16):
        s = starts[b:b + 16]; j = torch.tensor(s, device=le.DEV)
        for h, states in enumerate(zip(*(le.forecast(m, q, s, passes=n) for m in models))):
            X = torch.stack([le.state_to_velocity(x, grid, M) for x in states]); mu = X.mean(0); T = le.state_to_velocity(torch.fft.rfft2(truth["q"][j + h + 1]), fine, M)
            sq = lambda x: (fine.scale * (x.double() ** 2).sum((-3, -2, -1)))
            mean[b:b + 16, h] = mu.cpu().numpy(); err[b:b + 16, h] = sq(mu - T).cpu().numpy(); spread[b:b + 16, h] = sq(X - mu).mean(0).cpu().numpy()
    seconds = time.time() - t0; j = np.array(starts)[:, None] + 1 + np.arange(le.LEADS); energy, lost = (truth[k].cpu().numpy()[j] for k in ("energy", "outside"))
    Q = {str(h): np.sqrt((err + lost)[:, :h].sum(1) / energy[:, :h].sum(1)).tolist() for h in (2, 5, 20, 40)}
    single = {str(h): np.sqrt((err + spread + lost)[:, :h].sum(1) / energy[:, :h].sum(1)).tolist() for h in (2, 5, 20, 40)}; clock = []
    for s in [starts[0]] + [starts[i] for i in np.linspace(0, len(starts) - 1, 20).round().astype(int)]:      # the first one warms up
        if le.DEV == "cuda": torch.cuda.synchronize()
        t1 = time.time()
        for m in models:
            for x in le.forecast(m, q, [s], 20, n): pass
        if le.DEV == "cuda": torch.cuda.synchronize()
        clock.append(time.time() - t1)
    os.makedirs(a.out, exist_ok=True); free = {}
    if a.free_run:
        fields = np.zeros((200 if a.dry else FREE, 2, M, M), np.float32)
        for t, x in enumerate(le.forecast(models[0], q, [starts[0]], len(fields), n)): fields[t] = le.state_to_velocity(x, grid, M)[0].cpu().numpy()
        np.save(os.path.join(a.out, "free_run_fields.npy"), fields); free = dict(start_origin=starts[0] + 1, energy=(fine.scale * (fields.astype(np.float64) ** 2).sum((1, 2, 3))).tolist())
    if not a.scores_only: np.save(os.path.join(a.out, "member_mean.npy"), mean)
    rms = lambda d: {h: float(np.sqrt(np.mean(np.square(v)))) for h, v in d.items()}
    json.dump(dict(run=a.run, name=choice["name"], passes=n, seeds=choice["seeds"], origins=[s + 1 for s in starts], Q=Q, Q_single=single, Qrms=rms(Q), Qrms_single=rms(single), err_mean=err.tolist(), spread=spread.tolist(),
                   seconds=seconds, forecast_20_seconds=float(np.median(clock[1:])), free_run=free), open(os.path.join(a.out, "scores.json"), "w"))
    print(f"{choice['name']}, {len(models)} seeds, run {a.run}, {len(starts)} origins: Q2/5/20/40 " + " ".join(f"{v:.4f}" for v in rms(Q).values()), "| without averaging " + " ".join(f"{v:.4f}" for v in rms(single).values()), f"| one 20-save forecast {np.median(clock[1:]):.2f} s")


if __name__ == "__main__":
    main()
