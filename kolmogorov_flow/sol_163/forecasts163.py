"""Code 163: hold-out forecasts (runs 8 and 9, every 10th start) of the finished models, on a CPU. Each is the forecast that the common test scores:
the average over the seeds. Usage: python forecasts163.py <sol_diffusion of the backup> <long_159 of the backup> <saves> <output folder>"""
import json
import os
import sys
import time

import numpy as np
import torch

import local_edmd as le
from data import load_stats
from forecast157h import forecast as unet_forecast
from forecast157h import load
import h5py

SD, D159, H, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; DATA = f"{SD}/kf128_trainval.h5"; EVERY = 10
name = lambda f: f.replace("\\", "/").split("/")[-1]


@torch.no_grad()
def main():
    f = h5py.File(DATA); st = {k: torch.tensor(v).view(1, 2, 1, 1) for k, v in load_stats(DATA).items()}; fine = le.Grid(128)
    models = {}
    for kind in "ba":
        c = json.load(open(f"{D159}/choice159{kind}.json")); models[f"local_{kind}"] = ([torch.load(f"{D159}/{name(m)}", map_location="cpu", weights_only=False) for m in c["models"]], c["passes"])
    c = json.load(open(f"{SD}/runs157h/choice157h.json")); nets = [load(f"{SD}/{m}") for m in c["models"]]
    for r in (8, 9):
        starts = le.origins(f[f"run_{r}/V"].shape[0])[::EVERY]; V = lambda s: torch.from_numpy(f[f"run_{r}/V"][s:s + 1]); os.makedirs(OUT, exist_ok=True)
        for m, (seeds, passes) in models.items():
            out = np.zeros((len(starts), H, 2, 128, 128), np.float32); t = time.time(); grid = seeds[0].grid
            for i, s in enumerate(starts):
                q = torch.cat([grid.field(le.velocity_to_state(V(s + d), grid)) for d in (-1, 0)])
                for h, x in enumerate(zip(*(le.forecast(model, q, [1], H, passes) for model in seeds))): out[i, h] = torch.stack([le.state_to_velocity(y, grid, 128)[0] for y in x]).mean(0).numpy()
            np.save(f"{OUT}/{m}_run{r}.npy", out); print(m, len(seeds), "seeds, run", r, f"{time.time() - t:.0f} s", flush=True)
        out = np.zeros((len(starts), H, 2, 128, 128), np.float32); t = time.time()
        for a in range(0, len(starts), 5):
            b = starts[a:a + 5]; before, now = (torch.cat([V(s + d) for s in b]) for d in (-1, 0))
            for h, x in enumerate(zip(*(unet_forecast(n, before, now, H, st) for n in nets))): out[a:a + 5, h] = torch.stack(x).mean(0).numpy()
            print("U-Net, run", r, a + len(b), "of", len(starts), f"{time.time() - t:.0f} s", flush=True)
        np.save(f"{OUT}/unet_run{r}.npy", out)
    print("FORECASTS DONE")


if __name__ == "__main__": main()
