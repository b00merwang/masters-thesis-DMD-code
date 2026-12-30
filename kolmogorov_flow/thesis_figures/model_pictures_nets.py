"""One step of the U-Net, the diffusion model and the local EDMD with random features on the snapshot of the local EDMD picture (hold-out run 8), with
what happens inside each model. Final networks of Code 157. Input of model_pictures.py.
Usage, from sol_diffusion on Sol: python ../thesis_figures/model_pictures_nets.py snap.h5 out.h5     (snap.h5: V, three saves in a row)"""
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

sys.path[:0] = [".", "../sol_159"]
import local_edmd as le  # noqa: E402
from data import load_runs, load_stats  # noqa: E402
from forecast157h import load as load_unet  # noqa: E402
from model import EDM, UNet  # noqa: E402

snap, out = sys.argv[1:3]; t0 = time.time(); torch.set_grad_enabled(False)
S = h5py.File(snap)["V"][()].astype(np.float32); v, fe = load_runs("kf128_trainval.h5", [8])[8]
i = int(np.argmin(((v[:, 0, ::16, ::16] - S[1, 0, ::16, ::16]) ** 2).sum((1, 2)))); print("save (from 0) in run 8:", i, "largest difference", np.abs(v[i - 1:i + 2] - S).max())
assert np.abs(v[i - 1:i + 2] - S).max() < 1e-3
o = h5py.File(out, "w"); o["index0"] = i; o["V"] = v[i - 1:i + 2]
with h5py.File(out.replace("nets", "index_tmp"), "w") as w: w["index0"] = i; w["V"] = v[i - 1:i + 2]
os.replace(out.replace("nets", "index_tmp"), out.replace("nets", "index"))
st = {k: torch.tensor(x).view(1, 2, 1, 1) for k, x in load_stats("kf128_trainval.h5").items()}; b, n, a = (torch.from_numpy(v[i + d])[None] for d in (-1, 0, 1))
err = lambda x: float(((x - a) ** 2).sum().sqrt() / (a ** 2).sum().sqrt()); cond = torch.cat([(b - st["mean"]) / st["std"], (n - st["mean"]) / st["std"]], 1)
print("unchanged: error %.4f" % err(n))


def best(h, m=4):
    """the m channels that vary most over the grid"""
    s = h[0].flatten(1).std(1); return h[0][s.argsort(descending=True)[:m]].numpy()


# U-Net without noise: five networks averaged; inner fields of the first
c = json.load(open("runs157h/choice157h.json")); print(c.get("name")); F = []
for q, f in enumerate(c["models"]):
    net = load_unet(f); hooks = []
    if q == 0:
        for d, blocks in enumerate(net.net.down): hooks.append(blocks[-1].register_forward_hook(lambda m, x, y, d=d: o.create_dataset(f"unet/down{d}", data=best(y))))
        for d, blocks in enumerate(net.net.up): hooks.append(blocks[-1].register_forward_hook(lambda m, x, y, d=d: o.create_dataset(f"unet/up{3 - d}", data=best(y))))
    d = net(cond) * st["dstd"] + st["dmean"]; F.append(n + d); [h.remove() for h in hooks]
o["unet/forecast"] = torch.stack(F).mean(0)[0].numpy(); print("U-Net: error %.4f, one network %.4f (%.0f s)" % (err(torch.stack(F).mean(0)), err(F[0]), time.time() - t0)); o.flush()

# local EDMD with random features: five draws averaged
c = json.load(open("/scratch/bhwang10/k154/drive_mirror/long_159/choice159a.json")); print(c["name"], "passes", c["passes"]); F = []; fine = le.Grid(128)
for q, f in enumerate(c["models"]):
    m = torch.load(f, map_location="cpu", weights_only=False); g = m.grid; s0, s1 = (le.velocity_to_state(x, g) for x in (n, b)); F.append(le.state_to_velocity(m.step(s0, s1, c["passes"]), g, 128))
    if q == 0:
        z = m.passes[0].observables; o["locala/features"] = z([s0])[0, :6].numpy(); o["locala/count"] = z.count; o["locala/coordinates"] = z.filters[0](s0)[0, :6].numpy(); o["locala/now64"] = le.state_to_velocity(s0, g, 64)[0].numpy()
o["locala/forecast"] = torch.stack(F).mean(0)[0].numpy(); print("local EDMD, random features: error %.4f, one draw %.4f (%.0f s)" % (err(torch.stack(F).mean(0)), err(F[0]), time.time() - t0)); o.flush()

# diffusion model: 16 samples from each of the five networks; the way of the first sample from noise to the change
c = json.load(open("choice157d.json")); steps = c["sampling_steps"]; total = 0; print("diffusion", c["lr_tag"], c["train_steps"], steps)
for q, f in enumerate(c["models"]):
    ck = torch.load(f, map_location="cpu"); net = EDM(UNet()); net.load_state_dict(ck["ema"]); net.eval(); gen = torch.Generator().manual_seed(1000 * (q + 1) + 8)
    if q == 0:
        seen = []; plain = net.forward
        def watch(x, sigma, cond):                                                       # noqa: E301  the first of the two calls of every step sees the sample x of that step
            y = plain(x, sigma, cond); seen.append((float(sigma[0]), x[0].numpy().copy(), y[0].numpy().copy())); return y
        net.forward = watch
    x = net.sample(cond.expand(16, -1, -1, -1), steps, gen); y = n + x * st["dstd"] + st["dmean"]; total = total + y.sum(0, keepdim=True)
    if q == 0:
        s = seen[0::2]; o["diffusion/sigma"] = [e[0] for e in s]; o["diffusion/x"] = np.stack([e[1] for e in s]); o["diffusion/clean"] = np.stack([e[2] for e in s])
        o["diffusion/samples"] = y[:4].numpy(); o["diffusion/change"] = x[0].numpy(); print("one sample: error %.4f" % err(y[:1]))
    print("network %d: mean of 16 %.4f (%.0f s)" % (q + 1, err(y.mean(0, keepdim=True)), time.time() - t0), flush=True)
    if "diffusion/forecast" in o: del o["diffusion/forecast"]
    o["diffusion/forecast"] = (total / (16 * (q + 1)))[0].numpy(); o.flush()
print("diffusion model: error %.4f" % err(total / 80)); o["done"] = 1; o.close()
