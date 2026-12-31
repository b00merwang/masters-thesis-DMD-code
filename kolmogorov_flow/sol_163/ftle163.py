"""Code 163, a small extra measure: do the forecasts carry the fluid to the right places? (PROTOCOL_163_ftle.md)
Fluid particles are followed through the velocities of a forecast and through the true ones. The finite-time Lyapunov exponent (FTLE) is
ln(s) / T, with s the largest singular value of the gradient of the flow map over the time T (Tang and Walker 2012, Haller 2002).
Forward: from the start of the forecast to T. Backward: from T back to the start. Hold-out runs 8 and 9 only, no training, CPU.
    python ftle163.py check                                        formulas, and what the true flow needs (time step, saves, T)
    python ftle163.py score DIR NAME ...                    forecasts of forecasts163.py: DIR/NAME_run8.npy, every 10th start"""
import json
import math
import os
import sys

import h5py
import numpy as np
import torch

DATA = os.environ.get("DATA163", "kf128_trainval.h5"); DT, SUB, N, M = 0.2, 4, 256, 512         # time between saves; steps per save; particles per side; grid for the interpolation
L = 2 * math.pi


def refine(V, m=M):
    """(saves, 2, n, n) -> m x m, exact for band-limited fields"""
    n = V.shape[-1]; F = torch.fft.rfft2(V); G = torch.zeros(*V.shape[:-2], m, m // 2 + 1, dtype=F.dtype); h = n // 2
    G[..., :h, :h] = F[..., :h, :h]; G[..., m - h + 1:, :h] = F[..., n - h + 1:, :h]
    return torch.fft.irfft2(G, s=(m, m)) * (m / n) ** 2


def weights(t): return (-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2, (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2


def at(U, z, x):
    """velocity (u along x, w along z) at the places z, x; U: (2, m, m), axis 1 = z, axis 2 = x"""
    m = U.shape[-1]; a, b = z * (m / L), x * (m / L); i, j = a.floor(), b.floor(); wa, wb = weights(a - i), weights(b - j); i, j = i.long(), j.long(); U = U.reshape(2, -1); out = 0
    for p in range(4):
        r = (i + p - 1).remainder(m) * m
        for q in range(4): out = out + wa[p] * wb[q] * U[:, r + (j + q - 1).remainder(m)]
    return out


def path(V, z, x, back=False, sub=SUB):
    """places of the particles at every save; V: (saves + 1, 2, m, m). Between two saves the velocity is a cubic in time"""
    n = len(V) - 1; h = DT / sub
    if back: V = -V.flip(0)
    def vel(t, z, x):
        k = min(int(t + 1e-9), n - 1); w = weights(torch.tensor(t - k, dtype=torch.float64)); f = [V[k - 1] if k > 0 else 2 * V[0] - V[1], V[k], V[k + 1], V[k + 2] if k + 2 <= n else 2 * V[n] - V[n - 1]]
        u = at(sum(float(c) * g for c, g in zip(w, f)), z, x); return u[1], u[0]
    out = [(z, x)]
    for s in range(n * sub):
        t = s / sub; e = 1 / sub; a = vel(t, z, x); b = vel(t + e / 2, z + h / 2 * a[0], x + h / 2 * a[1]); c = vel(t + e / 2, z + h / 2 * b[0], x + h / 2 * b[1]); d = vel(t + e, z + h * c[0], x + h * c[1])
        z = z + h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]); x = x + h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        if (s + 1) % sub == 0: out.append((z, x))
    return out


def seeds(n=N): g = torch.arange(n, dtype=torch.float64) * L / n; return torch.meshgrid(g, g, indexing="ij")


def stretch(z, x):
    """ln of the largest singular value of the gradient of the flow map, from the particle grid (differences of fourth order, periodic)"""
    n = z.shape[-1]; z0, x0 = seeds(n); dz, dx = z - z0, x - x0; d = lambda f, a: (8 * (f.roll(-1, a) - f.roll(1, a)) - (f.roll(-2, a) - f.roll(2, a))) / (12 * L / n)
    A, B, C, D = 1 + d(dz, 0), d(dz, 1), d(dx, 0), 1 + d(dx, 1); s = A * A + B * B + C * C + D * D; det = A * D - B * C
    return 0.5 * torch.log((s + torch.sqrt((s * s - 4 * det * det).clamp(min=0))) / 2)


def origins(saves): return list(range(50, saves - 40, 20))                    # as in all models


def compare(P, T, f, g):
    """P, T: places in the forecast and in the true flow; f, g: ln stretching"""
    dist = torch.sqrt((P[0] - T[0]) ** 2 + (P[1] - T[1]) ** 2); a, b = f - f.mean(), g - g.mean(); top = lambda q: q >= torch.quantile(q.flatten(), 0.9)
    return dict(distance=float(dist.mean()), ftle=float((f - g).norm() / g.norm()), corr=float((a * b).sum() / a.norm() / b.norm()), ridges=float((top(f) & top(g)).sum() / top(g).sum()), mean=float(f.mean()), mean_true=float(g.mean()))


def check():
    torch.set_default_dtype(torch.float64); z, x = seeds(128); g = torch.arange(128) * L / 128
    # steady shear u = sin z: the particles move by T sin z; gradient [[1, 0], [T cos z, 1]]
    V = torch.stack([torch.sin(g)[:, None].expand(128, 128), torch.zeros(128, 128)])[None].expand(21, 2, 128, 128); R = refine(V); a = path(R, z, x)[-1]; c = 4 * torch.cos(z); s = 2 + c * c; exact = 0.5 * torch.log((s + torch.sqrt(s * s - 4)) / 2)
    e1 = float((a[1] - x - 4 * torch.sin(z)).abs().max()); e2 = float((stretch(*a) - exact).abs().max()); b = path(R, *a, back=True)[-1]; e3 = float(max((b[0] - z).abs().max(), (b[1] - x).abs().max()))
    # flow in time: u = cos(t), so that the displacement is sin(T)
    V = torch.stack([torch.stack([torch.full((128, 128), math.cos(DT * k)), torch.zeros(128, 128)]) for k in range(21)]); e4 = float((path(refine(V), z, x)[-1][1] - x - math.sin(4.0)).abs().max())
    print(f"shear flow: place {e1:.1e}, stretching {e2:.1e}, there and back {e3:.1e}; flow in time {e4:.1e}", flush=True); assert max(e1, e3) < 1e-4 and e2 < 1e-3 and e4 < 1e-3
    torch.set_default_dtype(torch.float32); f = h5py.File(DATA)
    for r in (8, 9):
        o = origins(len(f[f"run_{r}/V"])); rows = {}
        for s in o[::len(o) // 4][:4]:
            V = refine(torch.from_numpy(f[f"run_{r}/V"][s:s + 41])); z, x = seeds(); P = path(V, z, x); fine = path(V, z, x, sub=8); z2, x2 = seeds(512); Q = path(V[:21], z2, x2)[-1]
            U = V.clone(); U[1:40:2] = (9 * (V[0:39:2] + V[2:41:2]) - torch.cat([V[0:1], V[0:37:2]]) - torch.cat([V[4:41:2], V[40:41]])) / 16; rough = path(U, z, x)                     # every other save left out
            for h in (5, 10, 20, 30, 40):
                S = stretch(*P[h]); c = compare(fine[h], P[h], stretch(*fine[h]), S); d = compare(rough[h], P[h], stretch(*rough[h]), S); q = torch.quantile(S.flatten(), torch.tensor([0.1, 0.5, 0.9], dtype=S.dtype))
                rows.setdefault(h, []).append([*q.tolist(), c["ftle"], c["ridges"], d["ftle"], d["ridges"], d["distance"]])
            S = stretch(*P[20]); w = stretch(*Q)[::2, ::2]; rows.setdefault("grid", []).append([float((w - S).norm() / S.norm())])
        for h, v in rows.items():
            v = np.mean(v, 0); print(f"run {r}, " + (f"T {h * DT:.0f}: ln stretching 10/50/90% {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} | half the time step: FTLE {v[3]:.1e}, ridges {v[4]:.3f} | every other save: FTLE {v[5]:.3f}, ridges {v[6]:.3f}, distance {v[7]:.4f}" if h != "grid" else f"512 x 512 particles, T 4: FTLE {v[0]:.3f}"), flush=True)


def score():
    D, models = sys.argv[2], sys.argv[3:]; f = h5py.File(DATA); res = {}; every = 10
    for r in (8, 9):
        o = origins(len(f[f"run_{r}/V"])); X = {m: np.load(f"{D}/{m}_run{r}.npy", mmap_mode="r") for m in models}; H = min(x.shape[1] for x in X.values()); HS = [h for h in (10, 20, 40) if h <= H]
        for i in range(0, len(o), every):
            s = o[i]; k = o[(i + len(o) // 2) % len(o)]; true = torch.from_numpy(f[f"run_{r}/V"][s:s + H + 1]); T = refine(true); z, x = seeds(); P = path(T, z, x); B = {h: path(T[:h + 1], z, x, back=True)[-1] for h in HS}
            cases = {m: torch.cat([true[:1], torch.from_numpy(np.array(X[m][i // every][:H]))]) for m in models}; cases["unchanged flow"] = true[:1].expand(H + 1, 2, 128, 128); cases["true flow at another time"] = torch.from_numpy(f[f"run_{r}/V"][k:k + H + 1])
            for m, v in cases.items():
                W = refine(v); A = path(W, z, x); e = float(((v[1:21] - true[1:21]) ** 2).sum().sqrt() / (true[1:21] ** 2).sum().sqrt())
                for h in HS:
                    b = path(W[:h + 1], z, x, back=True)[-1]
                    for way, p, t in (("forward", A[h], P[h]), ("backward", b, B[h])): res.setdefault(m, {}).setdefault(f"{way} {h * DT:.0f}", []).append(dict(run=r, start=s, Q20=e, **compare(p, t, stretch(*p), stretch(*t))))
            json.dump(res, open(f"{D}/ftle163.json", "w")); print(r, s, flush=True)
    for way in res["unchanged flow"]:
        print(f"\n{way}: distance | FTLE error | correlation | ridges shared | mean stretching over true | Q20 (mean over {len(res['unchanged flow'][way])} starts)")
        for m in res: v = res[m][way]; g = lambda k: np.mean([a[k] for a in v]); print(f"  {m:28s} {g('distance'):.4f}  {g('ftle'):.4f}  {g('corr'):.4f}  {g('ridges'):.4f}  {g('mean') / g('mean_true'):.4f}  {g('Q20'):.4f}")
    print("SCORES DONE")


if __name__ == "__main__":
    with torch.no_grad(): check() if sys.argv[1] == "check" else score()
