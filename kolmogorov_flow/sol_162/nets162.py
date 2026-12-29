"""Code 162: the U-Net without noise (Code 157h) and the diffusion model (Code 157d) with the carried fields as 12 more input
channels. Training, sampling, forecasts and scores are the frozen scripts of those codes; only the first layer is wider and
the condition is longer. Run from the folder sol_diffusion:
    python ../sol_162/nets162.py train   unet|diffusion --carried FILE [options of train157.py]
    python ../sol_162/nets162.py forecast unet      --carried FILE [options of forecast157h.py]
    python ../sol_162/nets162.py forecast diffusion --carried FILE [options of forecast157_resume.py]
    python ../sol_162/nets162.py select   diffusion --carried FILE [options of forecast.py]      hold-out score, can be stopped and continued
    python ../sol_162/nets162.py check - --carried FILE --data FILE      stored inputs against inputs made on the spot"""
import json
import os
import runpy
import sys

sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import h5py
import numpy as np
import torch

import data
import model
import train157h
from physics162 import START, Physics, le

task, kind = sys.argv[1:3]
i = sys.argv.index("--carried"); CARRIED = sys.argv[i + 1]; del sys.argv[i:i + 2]
option = lambda name, default=None: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
DATA = option("--data", "kf128_trainval.h5")
PASSES = json.load(open(CARRIED.replace(".h5", ".json")))["passes"]
Plain, PlainDataset, plain_forward, plain_sample = model.UNet, data.PairDataset, train157h.Direct.forward, model.EDM.sample


def UNet(**k):
    return Plain(cin=18, **k)


class WithPhysics(PlainDataset):
    """the samples of Codes 157d and 157h with the carried fields after the two past saves"""

    def __init__(self, runs, stats):
        super().__init__(runs, stats)
        with h5py.File(CARRIED, "r") as f:
            self.P = {r: f[f"run_{r}/P"][:len(v)] for r, (v, _) in runs.items()}

    def __getitem__(self, i):
        cond, target = super().__getitem__(i); r, k = self.index[i]
        return torch.cat([cond, torch.from_numpy(self.P[r][k].astype(np.float32))]), target


physics = None


def complete(cond):
    """forecasts hand over the two past saves only: add the carried fields computed from them"""
    global physics
    if cond.shape[1] == 16: return cond
    s = data.load_stats(DATA)
    if physics is None: physics = Physics(s, PASSES)
    m, d = (torch.tensor(s[k], device=le.DEV).view(1, 2, 1, 1) for k in ("mean", "std")); c = cond.float().to(le.DEV)
    return torch.cat([c, physics(c[:, :2] * d + m, c[:, 2:4] * d + m)], 1).to(cond.device)


def direct_forward(self, cond): return plain_forward(self, complete(cond))
def sample(self, cond, *a, **k): return plain_sample(self, complete(cond), *a, **k)


def check():
    runs = data.load_runs(DATA, [15]); runs = {15: tuple(x[:120] for x in runs[15])}; ds = WithPhysics(runs, data.load_stats(DATA)); worst = 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for j in (0, len(ds) // 2, len(ds) - 1):
        c = ds[j][0][None].to(dev); live = complete(c[:, :4]); worst = max(worst, float((live - c).abs().max() / c[:, 4:].abs().max()))
        t = ds[j][1].to(dev); g = physics.grid; small = lambda x: g.field(torch.fft.rfft2(x.to(le.DEV)) * (g.k >= 4))   # damping and forcing act at |k| < 4 and are not in the carried fields
        far = float((small(c[0, 4 + 2 * START:6 + 2 * START]) - small(t)).norm() / small(t).norm())
        print(f"sample {j}: distance of the carried vorticity (start of path) from the true change, |k| >= 4: {far:.4f}"); assert far < 0.6, "the carried field is not a guess of the next save"
    print(f"stored against made on the spot: {worst:.1e} of the largest entry"); assert worst < 2e-3


if __name__ == "__main__":
    data.PairDataset, model.UNet, train157h.Direct.forward, model.EDM.sample = WithPhysics, UNet, direct_forward, sample
    if task == "check": check(); sys.exit()
    sys.argv = [sys.argv[0]] + sys.argv[3:]
    import train157
    train157.PairDataset, train157.UNet = WithPhysics, UNet
    if task == "train":
        if kind == "unet": train157.EDM = train157h.Direct
        train157.main()
    elif kind == "unet":
        import forecast157h
        forecast157h.UNet = UNet; forecast157h.main()
    else:
        import forecast157
        forecast157.UNet = UNet
        if task == "select":                                         # Code 157d's hold-out score through the same resuming sampler
            import forecast
            forecast.UNet = UNet; forecast157.main = forecast.main
        runpy.run_path("forecast157_resume.py", run_name="__main__")
