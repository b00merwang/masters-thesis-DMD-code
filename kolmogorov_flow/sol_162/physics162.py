"""Code 162: the physics of the local EDMD (Code 159b) as extra inputs for the other models (PROTOCOL_162).

The six carried fields come from the frozen class Carried of local_edmd.py: vorticity, velocity-sized state and stream function,
read off half way along and at the start of the path of the fluid that arrives at each grid point one save later. The path uses
the velocity at the last two saves. Path pass 1 extrapolates it; later path passes also use the velocity that belongs to the
vorticity carried along the path before. Nothing here is learned.
A network gets each field as a velocity change from the present save in the units of its target, so 12 channels.
    python physics162.py --data kf128_trainval.h5 --out kf128_carried.h5 [--dry]     inputs for all training samples
    python physics162.py --data kf128_trainval.h5 --out reference.h5 --reference N   a few samples to check carried162.m, N path passes"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "sol_159"), os.path.join(HERE, "..", "sol_diffusion")]
import local_edmd as le
from data import load_stats

START = 3                                                            # place of the vorticity at the start of the path
MAX_PASSES = 3                                                       # as many as the passes of the final local EDMD


class Physics:
    def __init__(self, stats, passes, n=128):
        self.grid, self.passes = le.Grid(n), passes
        self.dm, self.ds = (torch.tensor(stats[k], device=le.DEV).view(1, 1, 2, 1, 1) for k in ("dmean", "dstd"))

    def carried(self, before, now, passes=None):
        """velocities (B, 2, n, n) -> q^ of the present save and q^ of the six carried fields after every path pass"""
        g = self.grid; q, q0 = le.velocity_to_state(now, g), le.velocity_to_state(before, g); estimate, out = None, []
        for _ in range(passes or self.passes):
            fields = [q, q - q0] + ([estimate - q] if estimate is not None else [])
            c = torch.fft.rfft2(le.Carried(g, 2, estimate is not None)(fields)) * g.inside
            estimate = c[:, START]; out.append(c)
        return q, out

    @torch.no_grad()
    def __call__(self, before, now):
        with torch.autocast(le.DEV, enabled=False):
            q, out = self.carried(before.float(), now.float()); d = out[-1] - q[:, None]; b, c = d.shape[:2]
            v = le.state_to_velocity(d.flatten(0, 1), self.grid, self.grid.n).view(b, c, 2, self.grid.n, self.grid.n)
            return ((v - self.dm) / self.ds).flatten(1, 2)


def choose_passes(V, p):
    """one-save error of the carried vorticity itself after 1, 2 and 3 path passes, on training run 15"""
    err = torch.zeros(MAX_PASSES, dtype=torch.float64); size = 0.0; g = p.grid
    for a in range(1, len(V) - 1, 64):
        t = np.arange(a, min(a + 64, len(V) - 1)); x = [torch.from_numpy(V[t + s]).to(le.DEV) for s in (-1, 0, 1)]
        _, out = p.carried(x[0], x[1], MAX_PASSES); true = g.field(le.velocity_to_state(x[2], g)).double(); size += float((true ** 2).sum())
        for i, c in enumerate(out): err[i] += float(((g.field(c[:, START]).double() - true) ** 2).sum())
    return torch.sqrt(err / size).tolist()


def reference(a):
    s = load_stats(a.data)
    with h5py.File(a.data, "r") as f, h5py.File(a.out, "w") as o:
        V = [f[f"run_{r}/V"] for r in (2, 9)]; t = [(v, j) for v in V for j in (1, len(v) // 2, len(v) - 1)]
        b, n = (np.stack([v[j + d] for v, j in t]) for d in (-1, 0)); o["before"], o["now"], o["passes"] = b, n, a.reference
        o["P"] = Physics(s, a.reference)(torch.from_numpy(b).to(le.DEV), torch.from_numpy(n).to(le.DEV)).cpu().numpy()
        for k in ("dmean", "dstd"): o[k] = s[k]


def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True); a.add_argument("--out", required=True); a.add_argument("--dry", action="store_true"); a.add_argument("--reference", type=int); a = a.parse_args()
    if a.reference: return reference(a)
    t0 = time.time(); stats = load_stats(a.data); cap = 200 if a.dry else None
    with h5py.File(a.data, "r") as f, h5py.File(a.out + ".tmp", "w") as o:
        e = choose_passes(f["run_15/V"][:cap], Physics(stats, 1)); passes = 1 + int(np.argmin(e)); p = Physics(stats, passes)
        print("one-save error of the carried vorticity on run 15 after 1, 2, 3 path passes:", " ".join(f"{x:.5f}" for x in e), "->", passes, flush=True)
        o.attrs["passes"] = passes; o.attrs["one_save_error"] = e; largest = 0.0
        for r in le.TRAIN:
            V = f[f"run_{r}/V"][:cap]; d = o.create_dataset(f"run_{r}/P", (len(V), 12, 128, 128), dtype="f2", chunks=(16, 12, 128, 128))
            for s in range(1, len(V), 256):                          # row t belongs to the saves t-1 and t; row 0 stays zero
                rows = []
                for b in range(s, min(s + 256, len(V)), 32):
                    t = np.arange(b, min(b + 32, s + 256, len(V))); rows.append(p(torch.from_numpy(V[t - 1]).to(le.DEV), torch.from_numpy(V[t]).to(le.DEV)).cpu().numpy())
                x = np.concatenate(rows); assert np.isfinite(x).all(); largest = max(largest, float(np.abs(x).max())); d[s:s + len(x)] = x
            print(f"run {r}: {len(V)} saves, {time.time() - t0:.0f} s", flush=True)
        assert largest < 6e4, "too large for half precision"
        print(f"largest entry {largest:.1f}")
    os.replace(a.out + ".tmp", a.out)
    json.dump({"passes": passes, "one_save_error": e, "seconds": time.time() - t0}, open(a.out.replace(".h5", ".json"), "w"))


if __name__ == "__main__":
    main()
